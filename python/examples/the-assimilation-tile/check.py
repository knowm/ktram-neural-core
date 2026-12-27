"""Checks of this example's vectorized code against the library. Runs on a CPU in under a minute.

  lanes_match_library    lanes.PartBanks against ktram_neural_core.torch.timed.DwellClassifier: node
                         values, clean and noisy ramp levels, and the conductances after gated writes;
                         and the sparse write against the dense one
  devices_match_library  memristor.byte_drive and mss_drive against ByteDevice and MSSDevice
  crossbar_solve         memristor.solve_floating against a full nodal solve

    python check.py
"""
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from ktram_neural_core import ByteDevice, ByteProfile, MSSDevice  # noqa: E402
from ktram_neural_core.torch.timed import DwellClassifier, sweep_dwell  # noqa: E402

import lanes  # noqa: E402
from tile import STEPS, T  # noqa: E402


def expect(ok, what):
    if not ok:
        raise SystemExit(f"FAILED: {what}")
    print(f"ok: {what}", flush=True)


@torch.no_grad()
def lanes_match_library(dev="cpu", steps=200):
    gen = torch.Generator().manual_seed(0)
    lines, L = [40, 40, 41], 12
    for gain, gate, tolerance in ((64.0, 4, 1), (32.0, 16, 2), (64.0, 16, 4), (128.0, 64, 2)):
        banks = [lanes.PartBanks(lines, L, gain, device=dev) for _ in "ds"]
        ref = [DwellClassifier(L, k, 1, Vt=0.0, init="medium", seed=1 + m) for m, k in enumerate(lines)]
        for pb in banks:                                          # two lanes start near the ends of the byte range
            pb.ga[:, 0], pb.gb[:, 0], pb.ga[:, 1], pb.gb[:, 1] = 254.0, 2.0, 2.0, 254.0
        for m, r in enumerate(ref):
            r.ga.copy_(banks[0].ga[m, :, :lines[m], None])
            r.gb.copy_(banks[0].gb[m, :, :lines[m], None])
        same = True
        for step in range(steps):
            B = 4 if step % 7 else 3
            d = torch.randint(0, T + 1, (3, B, 41), generator=gen) * (torch.rand(3, B, 41, generator=gen) < 0.5)
            d[:2, :, 40] = 0
            goal = torch.randint(0, STEPS + 1, (3, B, L), generator=gen)
            up = torch.rand(3, B, L, generator=gen) < 0.3
            up[..., 0], up[..., 1] = True, False
            if step % 2:
                # The library's write takes a set of target lanes: RH on them, RL on the others that fired, RF on the
                # rest. Targets below, inside or above the band give the gated write the same instructions.
                gated = d * lanes._gate_mask(d, gate).long()
                for m, k in enumerate(lines):
                    x = d[m, :, :k, None]
                    y, _ = ref[m].read_dwell_y(x, T, gain=gain)
                    fired = ref[m].read_dwell_y(gated[m, :, :k, None], T, gain=gain)[0] > 0
                    goal[m] = torch.where(up[m], 1000, torch.where(fired, -1000, lanes.levels_from_y(y)))
                    ref[m].adapt_dwell(gated[m, :, :k, None], torch.where(up[m], torch.arange(L), -1), T, gain=gain)
                lanes.adapt(banks[0], d.to(dev), goal.to(dev), tolerance, gate)
                lanes.adapt_sparse(banks[1], d.to(dev), goal.to(dev), tolerance, gate)
                same &= all(torch.equal(getattr(banks[0], g)[m, :, :k].cpu().int(), getattr(ref[m], g)[..., 0].int())
                            for g in ("ga", "gb") for m, k in enumerate(lines))
            else:                                                 # random targets: the two forms of the gated write
                lanes.adapt(banks[0], d.to(dev), goal.to(dev), tolerance, gate)
                lanes.adapt_sparse(banks[1], d.to(dev), goal.to(dev), tolerance, gate)
                for m, r in enumerate(ref):
                    r.ga.copy_(banks[0].ga[m, :, :lines[m], None])
                    r.gb.copy_(banks[0].gb[m, :, :lines[m], None])
        tag = f"gain {gain:g}, gate {gate}, tolerance {tolerance}, {steps} batches"
        expect(same, f"gated write equals the library's write, device by device ({tag})")
        expect(all(torch.equal(getattr(banks[0], g), getattr(banks[1], g)) for g in ("ga", "gb")), f"sparse write equals dense write ({tag})")
        y, level = banks[0].y(d.to(dev)).cpu(), banks[0].levels(d.to(dev)).cpu()
        ok = True
        for m, k in enumerate(lines):
            x = d[m, :, :k, None]
            ok &= torch.equal(y[m], ref[m].read_dwell_y(x, T, gain=gain)[0])
            trip = sweep_dwell(ref[m], x, T, STEPS, mode="clean", gain=gain)
            ok &= torch.equal(level[m], torch.where(trip > 0, STEPS - trip + 1, 0))
        expect(ok, f"node values and clean ramp levels equal the library's ({tag})")
    one = lanes.PartBanks([40], L, 64.0)
    ref = DwellClassifier(L, 40, 1, Vt=0.0, init="medium", seed=1)
    x = torch.randint(0, T + 1, (32, 40), generator=gen)
    trip = sweep_dwell(ref, x[..., None], T, STEPS, mode="fp", generator=torch.Generator().manual_seed(3), T_dev=lanes.T_DEV, gain=64.0)
    level = one.levels(x[None], noisy=True, gen=torch.Generator().manual_seed(3))[0]
    expect(torch.equal(level, torch.where(trip > 0, STEPS - trip + 1, 0)), "noisy ramp levels equal the library's, draw for draw")


class Draws:
    """Hands preset draws to a library device."""

    def __init__(self, values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)

    def normal(self, mu, sigma):
        return mu + sigma * self.values.pop(0)


def devices_match_library(count=5000):
    import memristor as M
    gen = torch.Generator().manual_seed(17)

    def uniform():
        return torch.rand(count, generator=gen, dtype=torch.float64)

    for name, p in (("byte device", ByteProfile()), ("modified byte device", M.PROFILE)):
        unit = 2 ** p.frac_bits
        s = torch.floor(uniform() * (254 * unit + 1)) + unit
        dv = (uniform() - 0.5) * (1.2 if p.rate else 8.0)
        u = uniform()
        new = M.byte_drive(s, dv, p, u).tolist()
        wrong = 0
        for i in range(count):
            d = ByteDevice(s[i].item() / unit, p, Draws([u[i].item()]))
            d.drive(dv[i].item(), M.PULSE)
            wrong += d.g() * unit != new[i]
        expect(wrong == 0, f"{name}: {count} random pulses give the library's state")
    x, dv = uniform(), (uniform() - 0.5) * 1.2
    z = torch.randn(2, count, generator=gen, dtype=torch.float64)
    new, worst = M.mss_drive(x, dv, *z), 0.0
    for i in range(count):
        d = MSSDevice(x[i].item(), M.MSS, Draws(z[:, i].tolist()))
        d.drive(dv[i].item(), M.PULSE)
        worst = max(worst, abs(d.x - new[i].item()))
    expect(worst < 1e-12, f"MSS device: {count} random pulses, largest state difference {worst:.1e}")


def crossbar_solve():
    import memristor as M
    gen, worst = torch.Generator().manual_seed(0), 0.0
    for n in (2, 4, 8):
        for _ in range(5):
            g = torch.randint(1, 256, (n, n), generator=gen).double()
            r, c = torch.randint(n, (2,), generator=gen).tolist()
            seen, volts = M.solve_floating(g[None], r, c)
            A = torch.diag(torch.cat([g.sum(1), g.sum(0)]))       # nodes: n rows, then n columns
            A[:n, n:], A[n:, :n] = -g, -g.T
            free = [i for i in range(2 * n) if i not in (r, n + c)]
            v = torch.zeros(2 * n, dtype=torch.float64)
            v[r] = 1.0
            v[free] = torch.linalg.solve(A[free][:, free], -A[free, r])
            worst = max(worst, abs(seen.item() + (A @ v)[n + c].item()) / seen.item(), (volts[0] - (v[:n, None] - v[None, n:])).abs().max().item())
    expect(worst < 1e-12, f"floating-line solve against a nodal solve, largest difference {worst:.1e}")


if __name__ == "__main__":
    lanes_match_library()
    devices_match_library()
    crossbar_solve()
