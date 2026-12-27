"""How finely a frame's timing has to be resolved (Figure 2).

A sender is swept under noise, and a receiver forms the charge sum of weight * dwell. The
reference is the floating-point sum of w * (y)+. Four sources: the Chapter 8 stage-1 bank
read by the stage-2 bank's synapses ("real"), and three dense synthetic sets of lane outputs
read by random weights. Every source runs a 256-step ramp at coarser and coarser timing, and a
64-step ramp with the two back ends the chapter rejects: the geometric ramp and the averaging
divider. The real bank also runs ramps of 16 to 256 steps to measure the trip-step error.
"""

import argparse

import torch

import common as c
from ktram_neural_core.torch._lane import NoiseParams, sample_read
from ktram_neural_core.torch.timed import dwell_from_trip, order_dwell, ramp, sweep

STEPS = (16, 32, 64, 128, 256)            # ramp steps for the real bank
TICKS = (256, 128, 64, 32, 16, 8, 4, 2, 1)  # clocks per level on the 256-step ramp
SOURCES = ("real", "gaussian", "laplace", "lone_strong")
SIGMA = c.V_CMP / 0.05                    # the comparator, on the receiver's normalized value
FLOOR = 0.02                              # where the geometric ramp ends
B, G, L = 2000, 32, 16                    # synthetic samples, sender WTA Groups, lanes


def coarse_dwell(trip, T, s):
    """The study's coarse code: the trip is rounded up to a grid of s steps and the unit stays
    on from there, T - tick + 1 clocks. s = 1 is `dwell_from_trip(trip, T)`. For s > 1 the
    library's `dwell_from_trip(trip, T, s)` holds each fired unit s - 1 clocks longer."""
    tick = torch.div(trip + s - 1, s, rounding_mode="floor") * s
    return torch.where(trip > 0, (T - tick + 1).clamp(min=1), torch.zeros_like(trip))


def synthetic_sweep(y, m, T, mode, g, kind):
    """`sweep` for a set of lane outputs with no bank behind it, under the same noise law."""
    params, mt = NoiseParams(v_cmp=c.V_CMP), torch.full_like(y, m)
    trip = torch.zeros(y.shape, dtype=torch.int64)
    for t, level in enumerate(ramp(T, kind).tolist(), 1):
        read = y if mode == "clean" else sample_read(y, mt, c.T_DEV, params, generator=g)
        trip[(read >= level) & (trip == 0)] = t
    return trip


def charge_sum(dwell, w, mag):
    """The integrated value per receiver lane, and the same divided by the active magnitude."""
    d = dwell.reshape(len(dwell), -1).double()
    total, active = d @ w.T, d @ mag.T
    return total, torch.where(active > 0, total / active.clamp(min=1e-300), torch.zeros_like(total))


def averaged_divider(trip, T, w, mag, batch=200):
    """The rejected back end: at each step a divider reads the units that are on, and the
    frame's result is the average of those reads."""
    out = torch.zeros(len(trip), len(w), dtype=torch.float64)
    steps = torch.where(trip > 0, trip, torch.full_like(trip, T + 1)).reshape(len(trip), -1)
    for a in range(0, len(trip), batch):
        ts, idx = steps[a:a + batch].sort(dim=-1)               # units join in trip order
        on = (ts <= T).unsqueeze(-1)
        num = (w.T[idx] * on).cumsum(1)
        den = (mag.T[idx] * on).cumsum(1)
        following = torch.cat([ts[:, 1:], torch.full_like(ts[:, :1], T + 1)], dim=1)
        hold = (following - ts).clamp(min=0).double() * (ts <= T)
        read = torch.where(den > 0, num / den.clamp(min=1e-300), torch.zeros_like(num))
        out[a:a + batch] = (read * hold.unsqueeze(-1)).sum(1) / T
    return out


def score(value, normalized, target, target_normalized, g):
    """r2 with one global gain, per-slot winner agreement, and agreement behind the receiver's
    comparator for the code and for the floating-point target itself."""
    def winner(v):
        return v.reshape(-1, 16, 16).argmax(-1)

    def compared(v):
        return winner(v + SIGMA * torch.randn(v.shape, generator=g, dtype=v.dtype))

    best = winner(target)
    r = torch.corrcoef(torch.stack([value.flatten(), target.flatten()]))[0, 1].item()
    return dict(r2=r * r, agreement=c.agreement(winner(value), best),
                agreement_comparator=c.agreement(compared(normalized), best),
                float_comparator=c.agreement(compared(target_normalized), best))


def targets(y, w, mag):
    """(value, normalized) of the linear sum and of the logarithmic sum of the lane outputs."""
    out = []
    for x in (y.clamp(min=0), (y / FLOOR).clamp(min=1e-12).log().clamp(min=0)):
        x = x.reshape(len(y), -1)
        total = x @ w.T
        out.append((total, total / (x @ mag.T).clamp(min=1e-9)))
    return out


def load_sources(run_path):
    """{name: (lane outputs y, sweep function, w, mag)}. The sweep takes (T, mode, g, kind)."""
    run, ex = c.chain_run(run_path)
    config = torch.load(run / "models.pt", map_location="cpu", weights_only=True)["config"]
    images = ex.load_data(config)[0][2][0]
    code = ex.encoder_codes(ex.load_student(run, "learned").encoder, ex.patchify(images))
    sender = c.load_bank(run / "learned-stage1.npz", G)
    rx = c.load_bank(run / "learned-stage2.npz", 16)
    w, mag = (x.reshape(256, -1) for x in rx._diff_mag())

    # read_y and the active magnitude m are design-side values: they make the targets and set
    # the noise scale of the synthetic sets. No timing code comes from them.
    y, m = sender._y_m(code)

    def real_sweep(T, mode, g, kind):
        return sweep(sender, code, T, mode=mode, generator=g, kind=kind, T_dev=c.T_DEV)

    sources = {"real": (y.double(), real_sweep, w, mag)}

    s = torch.Generator().manual_seed(c.SEED + 1)
    w_syn = torch.randn(256, G * L, generator=s, dtype=torch.float64)
    mag_syn = w_syn.abs() + 0.5
    synthetic = {"gaussian": torch.randn(B, G, L, generator=s, dtype=torch.float64) * 0.35}
    # Laplace with scale 0.2, by the inverse of its distribution function, from its own stream.
    u = torch.rand(B, G, L, generator=torch.Generator().manual_seed(c.SEED + 2), dtype=torch.float64) - 0.5
    synthetic["laplace"] = -0.2 * u.sign() * torch.log1p(-2 * u.abs())
    lone = torch.randn(B, G, L, generator=s, dtype=torch.float64) * 0.05 + 0.05
    lone.scatter_(-1, torch.randint(0, L, (B, G, 1), generator=s), 0.9)
    synthetic["lone_strong"] = lone
    m_median = m.double().median().item()
    for name, ys in synthetic.items():
        ys = ys.clamp(-1, 1)
        sources[name] = (ys, lambda T, mode, g, kind, ys=ys: synthetic_sweep(ys, m_median, T, mode, g, kind),
                         w_syn, mag_syn)
    return sources


def noisy_sweep(swept, T, kind="linear"):
    """First-passage trips (a fresh noise draw at every step) and the generator, for scoring."""
    g = torch.Generator().manual_seed(c.SEED)
    return swept(T, "fp", g, kind), g


def levels(y, swept, w, mag):
    """One 256-step ramp read at every timing resolution, and as address order alone."""
    (linear, _), T = targets(y, w, mag), 256
    trip, g = noisy_sweep(swept, T)
    rows = [dict(levels=T // s, **score(*charge_sum(coarse_dwell(trip, T, s), w, mag), *linear, g)) for s in TICKS]
    rows.sort(key=lambda r: r["levels"])
    return dict(rows=rows, order_only=score(*charge_sum(order_dwell(trip), w, mag), *linear, g))


def rejected(y, swept, w, mag):
    """At 64 steps: the linear ramp's charge sum, its averaging divider, the geometric ramp."""
    (linear, log), T = targets(y, w, mag), 64
    trip, g = noisy_sweep(swept, T)
    out = dict(linear=score(*charge_sum(dwell_from_trip(trip, T), w, mag), *linear, g))
    divided = averaged_divider(trip, T, w, mag)
    out["averaging_divider"] = score(divided, divided, *linear, g)
    trip, g = noisy_sweep(swept, T, "geometric")
    charge = charge_sum(dwell_from_trip(trip, T), w, mag)
    out["geometric_vs_linear"] = score(*charge, *linear, g)
    out["geometric_vs_log"] = score(*charge, *log, g)
    return out


def ramp_steps(y, swept, w, mag):
    """The full-resolution code on ramps of 16 to 256 steps, and the error of its trip step."""
    linear, _ = targets(y, w, mag)
    rows = []
    for T in STEPS:
        trip, g = noisy_sweep(swept, T)
        clean = swept(T, "clean", None, "linear")
        error = (trip - clean)[(trip > 0) & (clean > 0)].double()
        rms = error.pow(2).mean().sqrt().item()
        rows.append(dict(steps=T, **score(*charge_sum(dwell_from_trip(trip, T), w, mag), *linear, g),
                         trip_rms_steps=rms, trip_rms_y=rms / T, trip_bias_steps=error.mean().item(),
                         fired_per_image=(trip > 0).sum((1, 2)).double().mean().item()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    c.add_chain_arguments(parser)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sources = load_sources(args.run)

    steps = ramp_steps(*sources["real"])
    for r in steps:
        print(f"real, {r['steps']:3d} steps: r2 {r['r2']:.4f}  behind the comparator "
              f"{r['agreement_comparator']:.3f} (float {r['float_comparator']:.3f})  trip error "
              f"{r['trip_rms_y']:.4f} of the ramp, bias {r['trip_bias_steps']:.3f} steps", flush=True)
    c.save("timing_resolution", {"ramp_steps": steps})

    by_level, at_64 = {}, {}
    for name in SOURCES:
        by_level[name] = levels(*sources[name])
        print(f"{name}: agreement " + "  ".join(f"{r['levels']}:{r['agreement']:.3f}" for r in by_level[name]["rows"])
              + f"  order only {by_level[name]['order_only']['agreement']:.3f}", flush=True)
        at_64[name] = rejected(*sources[name])
        print(f"{name}: r2 at 64 steps " + "  ".join(f"{k} {v['r2']:.4f}" for k, v in at_64[name].items()), flush=True)
    c.save("timing_resolution", {"levels": by_level, "at_64_steps": at_64})


if __name__ == "__main__":
    main()
