"""The symmetric-pair routine on the memristor model, and selectorless unit crossbars.

A standalone loop on one small bank: 256 lines and up to 16 signed outputs, with weights taken from
SmolLM2-360M's layer 3 (targets.pt) and Gaussian inputs in the tile's dwell code. It is not the
library's lane path. The devices are the library's own models in vectorized form; `check.py`
compares them with the library classes pulse by pulse.

devices, and the routine each one is taught with
  mss           the Generalized Metastable Switch model, default profile; symmetric pair
  byte-profile  the byte device with four changes that follow the MSS device: random rounding, a step
                proportional to the remaining range, two more bits of state, and the MSS switching
                rate against voltage (`ktram_neural_core.ByteProfile`); symmetric pair
  byte          the byte device; the gated write of lanes.py

The symmetric pair reads every lane with FFLV. A lane below its tolerance band gets FH then RH, a lane
above it FL then RL, and a lane inside it no pulse.

A unit crossbar of size n stores n x n pages, one per address, taught in rotation. The other lines of
a unit crossbar can be left out of the circuit ("selected": the selected device alone), biased so that
every unselected device sees a third of the write voltage ("v3"), or left floating ("floating").

    python memristor.py                                    # MSS, one selected pair, 163,840 tokens, seed 0
    python memristor.py --device byte-profile --seed 1
    python memristor.py --device byte --tokens 20480
    python memristor.py --n 2 --lines v3
"""
import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from ktram_neural_core import ByteProfile, MSSProfile  # noqa: E402

import lanes  # noqa: E402
from tile import LINES, STEPS, T  # noqa: E402

BATCH, GATE, VISIT = 4, 16, 8                 # tokens per write, lines per write, batches per page visit
MSS = MSSProfile()
RAIL, PULSE = 0.15, 20e-9                     # rails at 0.15 V put 0.30 V on the selected device; 0.002 of tau
PROFILE = ByteProfile(stochastic=True, proportional=True, rate=(MSS.Von, MSS.vt, PULSE / MSS.tau), frac_bits=2)
LANES = {1: 32, 2: 32, 4: 8, 8: 4}            # lanes per page for each unit crossbar size
TOKENS = {1: 163840, 2: 163840, 4: 81920, 8: 40960}


# ----- devices, vectorized -----

def round_half_up(x):
    return torch.floor(x + 0.5)


def byte_drive(s, dv, profile, uniform=None):
    """ByteDevice.drive: s in units of 2^-frac_bits, dv in volts, uniform draws for random rounding."""
    unit = 2 ** profile.frac_bits
    u = dv
    if profile.rate is not None:
        barrier, vt, alpha = profile.rate
        u = torch.sign(dv) * (127.0 * alpha / (1.0 + torch.exp(-(dv.abs() - barrier) / vt)))
    if profile.proportional:
        u = u * torch.where(u > 0, 255 * unit - s, s - unit) / 127.0
    else:
        u = u * unit
    if profile.stochastic:
        low = torch.floor(u)
        step = low + (uniform < u - low).to(u.dtype)
    else:
        step = round_half_up(u)
    return (s + step).clamp(unit, 255 * unit)


def mss_drive(x, dv, z_on, z_off, pulse=PULSE):
    """MSSDevice.drive, default profile: x is the share of switches that are on, z normal draws."""
    p, alpha = MSS, pulse / MSS.tau
    on = alpha * 1.0 / (1.0 + torch.exp(-(dv - p.Von) / p.vt))
    off = alpha * (1.0 - 1.0 / (1.0 + torch.exp(-(dv + p.Voff) / p.vt)))
    s_on = ((1.0 - x) * p.N * on * (1.0 - on)).clamp(min=0).sqrt()
    s_off = (x * p.N * off * (1.0 - off)).clamp(min=0).sqrt()
    n_on = round_half_up((1.0 - x) * p.N * on + s_on * z_on)
    n_off = round_half_up(x * p.N * off + s_off * z_off)
    return (x + (n_on - n_off) / p.N).clamp(0.0, 1.0)


# ----- a unit crossbar with floating lines -----

def solve_floating(G, r, c):
    """Unit crossbars G [N, n, n] with every unselected row and column floating, address (r, c), one volt
    from the selected row to the selected column. Returns the conductance the lane sees [N] and the
    voltage on every device [N, n, n]."""
    n = G.shape[-1]
    ri, ci = ([s] + [i for i in range(n) if i != s] for s in (r, c))
    P = G[:, ri][:, :, ci]
    inner, row_sum = P[:, 1:, 1:], P[:, 1:].sum(-1)
    A = torch.diag_embed(P[:, :, 1:].sum(1)) - inner.transpose(1, 2) @ (inner / row_sum[:, :, None])
    col = torch.linalg.solve(A, P[:, 0, 1:])                       # potentials of the floating columns
    row = (inner @ col[..., None])[..., 0] / row_sum               # and of the floating rows
    seen = P[:, 0, 0] + (P[:, 1:, 0] * row).sum(-1)
    one = torch.ones(len(G), 1, dtype=G.dtype)
    v = torch.cat([one, row], 1)[:, :, None] - torch.cat([0 * one, col], 1)[:, None, :]
    out = torch.empty_like(v)
    out[:, torch.tensor(ri)[:, None], torch.tensor(ci)[None, :]] = v
    return seen, out


# ----- the bank -----

def gaussian_codes(count, gen):
    """Dwell codes [count, 256] of Gaussian tokens, zoomed to the largest coefficient."""
    z = torch.randn(count, LINES // 2, generator=gen)
    c = torch.floor(z.abs() / z.abs().amax(-1, keepdim=True) * T + 0.5)
    return torch.stack([c * (z > 0), c * (z < 0)], -1).flatten(-2)


def levels(y):
    return lanes.levels_from_y(y).double()


class Bank:
    """`lanes` lanes by 256 lines, with an n x n unit crossbar for each device of a synapse pair."""

    def __init__(self, device, n, lines, seed, gain=256.0, tolerance=4):
        self.device, self.n, self.scheme, self.gain, self.tolerance = device, n, lines, gain, tolerance
        t = torch.load(HERE / "targets.pt")[f"{n}x{n}-seed{seed}"]
        w = t["weights"].float() * (t["gain"] / gain)              # the same outputs at another readout gain
        self.fs = t["scale"]
        self.lanes = 2 * w.shape[1]
        self.goal = torch.stack([w, -w], 2).flatten(1, 2).double()              # [pages, lanes, lines]
        self.gen = torch.Generator().manual_seed(5000 + seed)
        shape = (self.lanes, LINES, n, n)
        x = [(0.5 + 0.05 * torch.randn(shape, generator=self.gen, dtype=torch.float64)).clamp(0, 1) for _ in "ab"]
        self.profile = PROFILE if device == "byte-profile" else ByteProfile()
        self.unit = 2 ** self.profile.frac_bits
        self.state = x if device == "mss" else [torch.round(v * 254 * self.unit) + self.unit for v in x]
        self.pulsed = self.seen = 0

    def solve(self, x, want_volts):
        """What the lane reads of the selected address, in byte units, and the write's share per device."""
        r, c = self.r, self.c
        if self.scheme == "floating" and self.n > 1:
            lo, hi = (1 / MSS.Roff, 1 / MSS.Ron) if self.device == "mss" else (1.0, 255.0)
            g = lo + x * (hi - lo) if self.device == "mss" else x / self.unit
            seen, volts = solve_floating(g.reshape(-1, self.n, self.n), r, c)
            seen = (seen / (hi - lo) * 254.0).reshape(x.shape[:-2])
            return seen, volts.reshape(x.shape) if want_volts else None
        return 254.0 * x[..., r, c] if self.device == "mss" else x[..., r, c] / self.unit, None

    def select(self, page):
        """Address one page. The conductances the lanes see are kept and refreshed after each pulse."""
        self.page, (self.r, self.c) = page, divmod(page, self.n)
        self.g, self.volts = map(list, zip(*(self.solve(x, True) for x in self.state)))

    def refresh(self, k):
        for side, x in enumerate(self.state):
            g, volts = self.solve(x[:, k], True)
            self.g[side][:, k] = g
            if volts is not None:
                self.volts[side][:, k] = volts

    def y(self, d, weight=None):
        weight = self.g[0] - self.g[1] if weight is None else weight
        return (self.gain * (d.double() @ weight.T) / (255.0 * T * LINES)).clamp(-1.0, 1.0)

    def target(self, d):
        return levels(self.y(d, self.goal[self.page]))

    def pulse(self, side, k, dv):
        """One pulse on one side of the pairs on lines k. dv [lanes]: volts on the selected device."""
        n, r, c = self.n, self.r, self.c
        shape = (self.lanes, len(k), n, n)
        if self.device == "mss":                                   # drawn for every lane, driven or not
            z = torch.randn(2, *shape, generator=self.gen, dtype=torch.float64)
        else:
            z = torch.rand(1, *shape, generator=self.gen, dtype=torch.float64)
        live = dv.nonzero()[:, 0]
        if not len(live):
            return
        at = (live[:, None], k[None])
        x, dv = self.state[side][at], dv[live][:, None]
        v = torch.zeros_like(x)
        if n > 1 and self.scheme == "v3":
            v[:] = (-dv / 3.0)[..., None, None]
            v[:, :, r, :] = v[:, :, :, c] = (dv / 3.0)[..., None]
        elif n > 1 and self.scheme == "floating":
            v = self.volts[side][at] * dv[..., None, None]
        v[:, :, r, c] = dv
        z = z[:, live]
        new = mss_drive(x, v, z[0], z[1]) if self.device == "mss" else byte_drive(x, v, self.profile, z[0])
        self.state[side][at] = torch.where(v != 0, new, x)         # a device at zero volts is not driven

    def adapt(self, d):
        """One batch of the symmetric pair. Every token's decision uses the state at the start of the batch;
        the pulses are applied token by token on the token's 16 longest-dwell lines."""
        gate = torch.zeros_like(d, dtype=torch.bool).scatter_(-1, d.topk(GATE, dim=-1).indices, True) & (d > 0)
        level, goal = levels(self.y(d)), self.target(d)
        low, high = (level < goal - self.tolerance).double(), (level > goal + self.tolerance).double()
        for sign in (1.0, -1.0):                                   # FH / FL, then RH / RL
            rail = sign * RAIL
            for b, on in enumerate(gate):
                node = RAIL * (high[b] - low[b])              # the lane node is driven to the rail's potential or its negative
                act = low[b] + high[b]
                self.pulse(0, on.nonzero()[:, 0], (rail - node) * act)
                self.pulse(1, on.nonzero()[:, 0], (rail + node) * act)
            self.refresh(gate.any(0).nonzero()[:, 0])
        self.pulsed += 2 * int((low + high).sum())
        self.seen += len(d) * self.lanes

    def error(self, d):
        """Bank error over all pages on held-out codes d."""
        num = den = 0.0
        for page in range(self.n ** 2):
            self.page, (self.r, self.c) = page, divmod(page, self.n)
            g = [self.solve(x, False)[0] for x in self.state]
            out = []
            for level in (levels(self.y(d, g[0] - g[1])), self.target(d)):
                v = torch.where(level > 0, (level - 0.5) / STEPS, torch.zeros_like(level))
                out.append((v[:, 0::2] - v[:, 1::2]) * self.fs[page])
            num, den = num + ((out[0] - out[1]) ** 2).sum().item(), den + (out[1] ** 2).sum().item()
        return num / den


class GatedBank(Bank):
    """The gated write of lanes.py on the byte device, with the same weights, inputs and initial state."""

    def __init__(self, seed):
        super().__init__("byte", 1, "selected", seed, gain=64.0, tolerance=2)
        self.pb = lanes.PartBanks([LINES], self.lanes, self.gain)
        self.pb.ga, self.pb.gb = (x[None, ..., 0, 0].float() for x in self.state)

    def adapt(self, d):
        level = lanes.adapt(self.pb, d[None], self.target(d)[None], self.tolerance, GATE)
        self.pulsed += 2 * level.numel()
        self.seen += level.numel()
        self.state = [g[0, ..., None, None].double() for g in (self.pb.ga, self.pb.gb)]


@torch.no_grad()
def teach(device="mss", n=1, lines="selected", tokens=None, seed=0, checks=8, log=print):
    """Teach a bank from its initial state. `tokens` is per page. Returns (record, bank)."""
    if device == "byte" and n > 1:
        raise SystemExit("the byte device runs here with n = 1 only")
    t0 = time.time()
    tokens = tokens or TOKENS[n]
    bank = GatedBank(seed) if device == "byte" else Bank(device, n, lines, seed)
    held = gaussian_codes(256, torch.Generator().manual_seed(1000 + seed))
    gen = torch.Generator().manual_seed(2000 + seed)
    visits = max(1, tokens // (BATCH * VISIT))
    marks = {round(visits * (i + 1) / checks) for i in range(checks)}
    curve = [dict(tokens=0, bank_error=bank.error(held))]
    for i in range(1, visits + 1):
        for page in torch.randperm(n * n, generator=gen).tolist():
            bank.select(page)
            for _ in range(VISIT):
                bank.adapt(gaussian_codes(BATCH, gen))
        if i in marks:
            curve.append(dict(tokens=i * BATCH * VISIT, bank_error=bank.error(held)))
            log(f"{device} {n}x{n} {lines} seed {seed}: {curve[-1]['tokens']} tokens, bank error {curve[-1]['bank_error']:.5f}", flush=True)
    return dict(device=device, routine="gated write" if device == "byte" else "symmetric pair", n=n, lines=lines, seed=seed, lanes=bank.lanes, tokens=tokens, gain=bank.gain,
                tolerance=bank.tolerance, bank_error=curve[-1]["bank_error"], pulses_per_lane_per_token=bank.pulsed / bank.seen,
                seconds=round(time.time() - t0, 1), curve=curve), bank


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", choices=("mss", "byte-profile", "byte"), default="mss")
    p.add_argument("--n", type=int, choices=sorted(LANES), default=1, help="unit crossbar size n x n")
    p.add_argument("--lines", choices=("selected", "v3", "floating"), default="selected", help="the unselected lines of a unit crossbar")
    p.add_argument("--tokens", type=int, help="tokens per page (default: the chapter's)")
    p.add_argument("--seed", type=int, default=0, help="0 to 2 for n = 1, else 0")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    r, _ = teach(a.device, a.n, a.lines, a.tokens, a.seed)
    out = HERE / "figures" / f"memristor-{a.device}-n{a.n}-{a.lines}-t{r['tokens']}-seed{a.seed}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1) + "\n")
    print(f"bank error {r['bank_error']:.5f}, {r['pulses_per_lane_per_token']:.3f} pulses per lane per token, {r['seconds']:.0f}s: {out}")


if __name__ == "__main__":
    main()
