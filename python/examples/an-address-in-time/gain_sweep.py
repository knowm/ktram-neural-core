"""The receiver's gain, capacitor spread and leakage, on the Chapter 8 banks (Figure 3).

The stage-1 bank is swept once under noise. The stage-2 bank reads its timing through the dwell
receiver. Scores are per-slot winner agreement with the floating-point sum of w * (y)+.
"""

import argparse

import torch

import common as c
from ktram_neural_core.torch.timed import dwell_from_trip, order_dwell, sweep

HOLD = 64                 # clocks between frame end and the end of the receiver's own sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    c.add_chain_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run, ex = c.chain_run(args.run)
    config = torch.load(run / "models.pt", map_location="cpu", weights_only=True)["config"]
    images = ex.load_data(config)[0][2][0]
    code = ex.encoder_codes(ex.load_student(run, "learned").encoder, ex.patchify(images))
    sender = c.load_bank(run / "learned-stage1.npz", 32)
    rx = c.load_bank(run / "learned-stage2.npz", 16, Vt=-1.0, N=1)

    g = torch.Generator().manual_seed(c.SEED)
    trip = sweep(sender, code, c.T, generator=g, T_dev=c.T_DEV)

    # The floating-point target. read_y is used here only; no code comes from it.
    y = sender.read_y(code).double().clamp(min=0).reshape(len(images), -1)
    diff, mag = (w.reshape(256, -1) for w in rx._diff_mag())
    total = y @ diff.T
    target = total.reshape(-1, 16, 16).argmax(-1)

    s = torch.Generator().manual_seed(c.SEED + 7)
    spread = {pct: 1 + pct / 100 * (2 * torch.rand(16, 16, generator=s, dtype=torch.float64) - 1) for pct in (30, 10)}
    conditions = {f"gain {v}": dict(gain=v) for v in (1.0, 0.125, 0.25, 0.5, 2.0, 4.0, 8.0)}
    conditions.update({f"spread {p}%": dict(lane_gain=spread[p]) for p in (10, 30)})
    conditions.update({f"clock x{v}": dict(clock=v) for v in (0.5, 2.0)})
    conditions.update({f"leak {v}": dict(leak=v, hold=HOLD) for v in (0.001, 0.003, 0.01, 0.03)})
    rows = []
    for name, dwell in (("full", dwell_from_trip(trip, c.T)), ("16 levels", dwell_from_trip(trip, c.T, 4)),
                        ("order only", order_dwell(trip))):
        for condition, kw in conditions.items():
            v, _ = rx.read_dwell_y(dwell, c.T, **kw)
            rows.append(dict(
                code=name, condition=condition,
                clean=c.agreement(rx.read_dwell(dwell, c.T, **kw)[..., 0], target),
                noisy=c.agreement(rx.read_dwell_sampled(dwell, c.T, c.T_DEV, generator=g, **kw)[..., 0], target),
                swing_p99=v.abs().flatten().quantile(0.99).item(), clipped=(v.abs() >= 1).double().mean().item()))
            r = rows[-1]
            print(f"{name:10s} {condition:12s} clean {r['clean']:.3f}  noisy {r['noisy']:.3f}  "
                  f"swing {r['swing_p99']:.2f}  clipped {r['clipped']:.3f}", flush=True)
    norm = total / (y @ mag.T).clamp(min=1e-9)
    noisy = norm + c.V_CMP / 0.05 * torch.randn(norm.shape, generator=g, dtype=norm.dtype)
    reference = c.agreement(noisy.reshape(-1, 16, 16).argmax(-1), target)
    fired = (trip > 0).sum((1, 2)).double().mean().item()
    print(f"floating-point target under the same comparator {reference:.3f}; {fired:.1f} of 512 lanes fire")
    c.save("gain_sweep", dict(rows=rows, float_under_comparator=reference, fired_per_image=fired))


if __name__ == "__main__":
    main()
