"""A bank of tiles on emulated lanes: the timed read, the ramp readout and the gated write.

`PartBanks` holds one timed-lane bank per 128-coefficient slice, each with 2 D lanes, and runs them
as one batched matrix product on a CPU or a GPU. Each slice computes what the library's
`ktram_neural_core.torch.timed.DwellClassifier` computes: the same initial state, the same node
value, the same ramp sweep and the same rounding. `check.py` compares them. Every write is a pulse
of the instruction set on the byte device.

The last slice has one extra line that is on for the whole frame. It carries no target, but it takes
part in the read, in the gate and in the writes. All results in the chapter were taught with it.

This is a simulation of the timed-lane path. The integer sums are exact in float32 because every
partial sum stays below 2^24.
"""
import torch

from ktram_neural_core.torch._lane import GMAX, GMIN, java_round
from ktram_neural_core.torch.timed import DwellClassifier, ramp

from tile import STEPS, T, pad_in

T_DEV = 0.02                 # device read-noise gain

torch.backends.cuda.matmul.allow_tf32 = False      # TF32 products would not be exact
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def levels_from_y(y, steps=STEPS):
    """The ramp level of a node value: 0 = never tripped, `steps` = tripped at the first step."""
    return torch.where(y >= 0, (torch.floor(y * steps) + 1).clamp(max=steps), torch.zeros_like(y)).to(torch.int64)


class PartBanks:
    """M independent banks in one tensor [M, L, Kmax]. `lines` gives each bank's line count."""

    def __init__(self, lines, lanes, gain, seed=1, device="cpu"):
        self.lines, self.lanes, self.gain = list(lines), lanes, float(gain)
        self.device = torch.device(device)
        ga = torch.full((len(lines), lanes, max(lines)), 128, dtype=torch.int32)
        gb = ga.clone()
        for m, k in enumerate(lines):
            b = DwellClassifier(lanes, k, 1, Vt=0.0, init="medium", seed=seed + m)
            ga[m, :, :k], gb[m, :, :k] = b.ga[..., 0], b.gb[..., 0]
        self.vf, self.vr, self.noise = b.vf, b.vr, b.noise
        self.ga, self.gb = ga.to(self.device, torch.float32), gb.to(self.device, torch.float32)
        self.kdiv = torch.tensor([float(GMAX * T * k) for k in lines], dtype=torch.float64, device=self.device).view(-1, 1, 1)

    def state(self):
        return dict(lines=self.lines, lanes=self.lanes, gain=self.gain,
                    ga=self.ga.to(torch.uint8).cpu(), gb=self.gb.to(torch.uint8).cpu())

    def load(self, st):
        assert list(st["lines"]) == self.lines and st["lanes"] == self.lanes and st["gain"] == self.gain
        self.ga.copy_(st["ga"].to(self.device, torch.float32))
        self.gb.copy_(st["gb"].to(self.device, torch.float32))

    def y(self, d, need_m=False):
        """Node values [M, B, L] (float64) of dwell codes d [M, B, Kmax], and the active magnitude."""
        f = d.float()
        top = torch.bmm(f, (self.ga - self.gb).transpose(1, 2)).double()
        y = (self.gain * top / self.kdiv).clamp(-1.0, 1.0)
        if not need_m:
            return y
        ticks = torch.tensor(float(T), dtype=torch.float64, device=self.device)
        return y, torch.bmm(f, (self.ga + self.gb).transpose(1, 2)).double() / ticks

    def levels(self, d, noisy=False, gen=None):
        """Ramp levels [M, B, L]. A noisy read draws fresh device and comparator noise at every step."""
        if not noisy:
            return levels_from_y(self.y(d))
        y, m = self.y(d, need_m=True)
        sigma = self.noise.sigma(y, m, T_DEV)
        vref = ramp(STEPS).to(self.device)
        trip = torch.zeros(y.shape, dtype=torch.int64, device=self.device)
        for t in range(1, STEPS + 1):
            yn = (y + sigma * torch.randn(y.shape, generator=gen, dtype=y.dtype, device=self.device)).clamp(-1.0, 1.0)
            trip[(yn >= float(vref[t - 1])) & (trip == 0)] = t
        return torch.where(trip > 0, STEPS - trip + 1, torch.zeros_like(trip))


# ----- the gated write -----

def default_tolerance(gate):
    return 1 if gate <= 4 else 2


def _gate_mask(d, gate):
    """1 on each token's `gate` longest-dwell lines that are on."""
    idx = d.float().topk(min(gate, d.shape[-1]), dim=-1).indices
    return (torch.zeros(d.shape, dtype=torch.bool, device=d.device).scatter_(-1, idx, True) & (d > 0)).float()


def _feedback(pb, y2, low, high):
    """Per-lane steps of the second pulse: RH on a low lane, RL on a high lane, RF on the rest."""
    vy = pb.vr * y2
    dga, dgb = java_round(pb.vr - vy).to(torch.int32), java_round(vy + pb.vr).to(torch.int32)
    full = int(java_round(torch.tensor(float(2 * pb.vr))).item())
    return (torch.where(low, 0, torch.where(high, full, dga)),
            torch.where(low, full, torch.where(high, 0, dgb)))


@torch.no_grad()
def adapt(pb, d, target, tolerance, gate):
    """One batch of the gated write. d [M, B, Kmax] dwell codes, target [M, B, L] levels.

    1. A low-voltage read (FFLV) of the whole token gives each lane's level.
    2. FF, then RH, RL or RF, on the token's `gate` longest-dwell lines. A lane more than
       `tolerance` levels below its target gets RH, one above it gets RL, one inside gets RF.

    The batch's steps are summed and clamped once per pulse. Returns the levels read in step 1."""
    w = _gate_mask(d, gate)
    level = levels_from_y(pb.y(d))
    low, high = level < target - tolerance, level > target + tolerance
    ds = d.float() * w

    def pulse(dga, dgb):
        pb.ga.add_(torch.bmm(dga.float().transpose(1, 2), w)).clamp_(GMIN, GMAX)
        pb.gb.add_(torch.bmm(dgb.float().transpose(1, 2), w)).clamp_(GMIN, GMAX)

    vy = pb.vf * pb.y(ds)
    pulse(java_round(pb.vf - vy).to(torch.int32), java_round(vy + pb.vf).to(torch.int32))
    pulse(*_feedback(pb, pb.y(ds), low, high))
    return level


@torch.no_grad()
def adapt_sparse(pb, d, target, tolerance, gate):
    """`adapt` with the same arithmetic, touching only the lines the batch gated. Faster on a GPU."""
    M, B, K = d.shape
    w = _gate_mask(d, gate)
    f = d.float()
    fs = f * w

    def read(x):
        top = torch.bmm(x, pb.ga.transpose(1, 2)) - torch.bmm(x, pb.gb.transpose(1, 2))
        return (pb.gain * top.double() / pb.kdiv).clamp(-1.0, 1.0)

    y = read(torch.cat([f, fs], 1))
    level = levels_from_y(y[:, :B])
    low, high = level < target - tolerance, level > target + tolerance
    n = min(K, B * min(gate, K))
    cols = torch.topk((w.amax(1) > 0).float(), n, dim=1).indices                 # holds every gated line
    ws = w.gather(2, cols[:, None, :].expand(M, B, n))
    at = cols[:, None, :].expand(M, pb.lanes, n)

    def pulse(dga, dgb):
        for g, dg in ((pb.ga, dga), (pb.gb, dgb)):
            g.scatter_(2, at, g.gather(2, at).add_(torch.bmm(dg.float().transpose(1, 2), ws)).clamp_(GMIN, GMAX))

    vy = pb.vf * y[:, B:]
    pulse(java_round(pb.vf - vy).to(torch.int32), java_round(vy + pb.vf).to(torch.int32))
    pulse(*_feedback(pb, read(fs), low, high))
    return level


# ----- a converted matrix on lanes -----

def new_banks(tb, device):
    """Untaught banks for a converted matrix, at the library's seeded initial state."""
    return PartBanks([2 * tb.w] * (tb.M - 1) + [2 * tb.w + 1], 2 * tb.W0.shape[-1], tb.gain, device=device)


@torch.no_grad()
def encode(tb, x, device, chunk=8192):
    """Inputs x [N, F] -> (dwell codes [N, M, 2w + 1] uint8, zoom [N, M])."""
    x = pad_in(x, tb.M * tb.w)
    ds, ss = [], []
    for c in range(0, x.shape[0], chunk):
        zs, s = tb.zoomed(tb.pre(x[c:c + chunk].to(device)))
        d = torch.zeros(zs.shape[0], tb.M, 2 * tb.w + 1, dtype=torch.uint8, device=zs.device)
        d[..., :2 * tb.w] = torch.round(tb.units(zs) * T).to(torch.uint8)
        d[:, -1, -1] = T
        ds.append(d)
        ss.append(s)
    return torch.cat(ds), torch.cat(ss)


@torch.no_grad()
def targets(tb, d, chunk=1024):
    """The stand-in's own readout levels on dwell codes d, as lanes [N, M, 2D]: lane 2j is output
    j's positive part and lane 2j + 1 its negative part."""
    out = []
    for c in range(0, d.shape[0], chunk):
        f = tb.slice_out(d[c:c + chunk, :, :2 * tb.w].float() / T)
        a = (torch.floor(f.abs() / tb.fs * STEPS) + 1).clamp(max=STEPS)
        out.append(torch.stack([torch.where(f > 0, a, 0.0), torch.where(f < 0, a, 0.0)], -1).flatten(-2).to(torch.uint8))
    return torch.cat(out)


def decode(level, tb, s):
    """Lane levels [N, M, 2D] -> outputs [N, D] without W mu and the bias."""
    v = torch.where(level > 0, (level.float() - 0.5) / STEPS, torch.zeros((), device=level.device))
    return ((v[..., 0::2] - v[..., 1::2]) * tb.fs * s[..., None]).sum(1)
