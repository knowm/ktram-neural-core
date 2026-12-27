"""The sender: a bank's rank cut swept down a ramp of T levels, and the digital objects it emits.

Every trip step here comes from `Classifier.read` or `Classifier.read_sampled` with Vt set to
the ramp's level at that step. A lane's trip step is the first cut it appears in. Modes:
"clean" = `read`; "fp" = a fresh noise draw per step (first passage, what a strobed comparator
does); "sd" = the generator reseeded before every step so the whole sweep sees one draw.
"""
import torch


def ramp(T, kind="linear", floor=0.02, vmax=1.0, vt=0.0):
    """Reference level at steps 1..T, descending. Linear ends at vt; geometric at floor.

    The linear ramp makes dwell proportional to (y - vt)+, the weighted sum's input. The
    geometric ramp makes it proportional to a logarithm of y, which is a different sum."""
    t = torch.arange(1, T + 1, dtype=torch.float64)
    if kind == "linear":
        return vmax - t * (vmax - vt) / T
    if kind == "geometric":
        r = (floor / vmax) ** (1.0 / T)
        return vmax * r ** t
    raise ValueError(kind)


def sweep(bank, aat, T, mode="fp", generator=None, kind="linear", T_dev=0.02, seed=0,
          per_group=False):
    """Trip steps [B, G, L] (or [B, L] for a flat bank), int64, 0 = never tripped.

    Uses the bank's own `read` / `read_sampled` with Vt stepped down the ramp; the bank's
    Vt and N are restored afterwards. N is widened to every lane for the sweep so that each
    cut is the full set above the level."""
    vref = ramp(T, kind)
    Vt0, N0 = bank.Vt, bank.N
    bank.N = None
    L = bank.num_lanes
    trip = None
    try:
        for t in range(1, T + 1):
            bank.Vt = float(vref[t - 1])
            if mode == "clean":
                out = bank.read(aat, per_group=per_group)
            else:
                if mode == "sd":
                    generator.manual_seed(seed)
                out = bank.read_sampled(aat, T_dev, generator=generator, per_group=per_group)
            idx = torch.where(out >= 0, out, torch.full_like(out, L))
            pres = torch.zeros(*out.shape[:-1], L + 1, dtype=torch.bool)
            pres.scatter_(-1, idx, True)
            pres = pres[..., :L]
            if trip is None:
                trip = torch.zeros(pres.shape, dtype=torch.int64)
            trip[pres & (trip == 0)] = t
    finally:
        bank.Vt, bank.N = Vt0, N0
    return trip


# ----- dwell: how long the receiver's enable latch holds each unit on -----

def dwell_from_trip(trip, T, s=1):
    """Dwell = clocks on, for a latch set at the trip step and cleared at the frame end.
    With a tick grid of s steps the trip is rounded up to the next tick and each tick is s
    clocks (the coarse record, identical to replaying `record(trip, s)`), so T / s is the
    number of dwell levels. s = 1 is the full-resolution code; s = T keeps the set only, every
    fired line on for the whole frame."""
    fired = trip > 0
    tk = torch.div(trip + s - 1, s, rounding_mode="floor")                # trip in ticks
    return torch.where(fired, ((T // s) - tk + 1).clamp(min=1) * s, torch.zeros_like(trip))


def order_dwell(trip):
    """Address order alone: dwell assigned by rank in the emitted stream, one clock per entry,
    ties broken by (group, lane) as the arbiter does. The timing is discarded."""
    B = trip.shape[0]
    n = trip[0].numel()
    fired = trip > 0
    key = torch.where(fired, trip, torch.full_like(trip, trip.max().item() + 1)).reshape(B, -1)
    key = key * n + torch.arange(n).view(1, -1)
    rank = key.argsort(dim=-1).argsort(dim=-1)
    M = fired.reshape(B, -1).sum(-1, keepdim=True)
    return torch.where(fired.reshape(B, -1), M - rank, torch.zeros_like(rank)).reshape(trip.shape)


# ----- the record: A1 D1 ... AN DN -----

def record(trip, s=1):
    """Per image: int64 tensor [M, 2] of (flat address, delta) in trip order. Delta is the
    step gap to the previous entry (first: from step 0), on the tick grid s (in ticks)."""
    B = trip.shape[0]
    out = []
    flat = trip.reshape(B, -1)
    for b in range(B):
        t = flat[b]
        fired = (t > 0).nonzero().flatten()
        tt = torch.div(t[fired] + s - 1, s, rounding_mode="floor")        # trip in ticks
        order = torch.argsort(tt * flat.shape[1] + fired)                  # stable arbiter order
        a, tk = fired[order], tt[order]
        d = tk - torch.cat([tk.new_zeros(1), tk[:-1]])
        out.append(torch.stack([a, d], dim=1))
    return out


def dwell_from_record(recs, T, shape, s=1):
    """Replay: a down-counter loaded with each delta; at zero the next address latches.
    Frame = T/s ticks. Returns dwell in clocks (ticks x s) shaped like the trip tensor."""
    B = len(recs)
    out = torch.zeros(B, int(torch.tensor(shape).prod()), dtype=torch.int64)
    frame = T // s
    for b, r in enumerate(recs):
        if len(r) == 0:
            continue
        tk = r[:, 1].cumsum(0)
        out[b, r[:, 0]] = ((frame - tk + 1).clamp(min=1)) * s
    return out.reshape(B, *shape)


# ----- the live stream, for banks in lockstep -----

def stream(trip):
    """Per image: the sender's output events in order: -1 = a step (tick), else a flat
    address, exactly as ADDR/VALID/STEP would carry them."""
    B = trip.shape[0]
    T = int(trip.max().item())
    out = []
    flat = trip.reshape(B, -1)
    for b in range(B):
        ev = []
        t = flat[b]
        for step in range(1, T + 1):
            ev.append(-1)
            ev.extend((t == step).nonzero().flatten().tolist())
        out.append(torch.tensor(ev, dtype=torch.int64))
    return out


def dwell_from_stream(streams, T, shape):
    """The latch stream clocked by ticks: a line on from its address to the frame end."""
    B = len(streams)
    out = torch.zeros(B, int(torch.tensor(shape).prod()), dtype=torch.int64)
    for b, ev in enumerate(streams):
        ticks = 0
        for e in ev.tolist():
            if e < 0:
                ticks += 1
            else:
                out[b, e] = T - ticks + 1
    return out.reshape(B, *shape)


def sweep_dwell(bank, dwell, T_in, T, mode="fp", generator=None, kind="linear", T_dev=0.02,
                seed=0, **kw):
    """The sweep of a bank that itself reads dwell (a DwellClassifier): its integrating read,
    rank-cut at the ramp's level each step. Same contract as `sweep`."""
    vref = ramp(T, kind)
    Vt0, N0 = bank.Vt, bank.N
    bank.N = None
    L = bank.num_lanes
    trip = None
    try:
        for t in range(1, T + 1):
            bank.Vt = float(vref[t - 1])
            if mode == "clean":
                out = bank.read_dwell(dwell, T_in, **kw)
            else:
                if mode == "sd":
                    generator.manual_seed(seed)
                out = bank.read_dwell_sampled(dwell, T_in, T_dev, generator=generator, **kw)
            idx = torch.where(out >= 0, out, torch.full_like(out, L))
            pres = torch.zeros(*out.shape[:-1], L + 1, dtype=torch.bool)
            pres.scatter_(-1, idx, True)
            pres = pres[..., :L]
            if trip is None:
                trip = torch.zeros(pres.shape, dtype=torch.int64)
            trip[pres & (trip == 0)] = t
    finally:
        bank.Vt, bank.N = Vt0, N0
    return trip
