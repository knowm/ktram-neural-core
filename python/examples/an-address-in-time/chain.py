"""Teach a fresh stage-2 bank from the timing of the Chapter 8 stage-1 bank.

Arms: `exact` teaches on the zero-threshold sweep and also reads the taught bank under +-30%
capacitor spread. `signed` sweeps through negative outputs too, which turns every line on.
"""

import argparse

import torch

import common as c
from ktram_neural_core.torch import Classifier, NoiseParams
from ktram_neural_core.torch.timed import DwellClassifier, dwell_from_trip, ramp, sweep


def signed_sweep(bank, aat, g):
    """`sweep` with the ramp running from +1 to -1. The first cut a lane appears in is its trip."""
    vt, n = bank.Vt, bank.N
    trip = torch.zeros(len(aat), bank.num_groups, bank.num_lanes, dtype=torch.int64)
    bank.N = None
    for t, level in enumerate(ramp(c.T, vt=-1.0).tolist(), 1):
        bank.Vt = level
        out = bank.read_sampled(aat, c.T_DEV, generator=g)
        on = torch.zeros(*trip.shape[:-1], bank.num_lanes + 1, dtype=torch.bool)
        on = on.scatter_(-1, torch.where(out >= 0, out, bank.num_lanes), True)[..., :-1]
        trip[on & (trip == 0)] = t
    bank.Vt, bank.N = vt, n
    return trip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    c.add_chain_arguments(parser)
    parser.add_argument("--arms", nargs="+", choices=("exact", "signed"), default=["exact", "signed"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run, ex = c.chain_run(args.run)
    checkpoint = torch.load(run / "models.pt", map_location="cpu", weights_only=True)
    splits = dict(zip(("train", "val", "test"), ex.load_data(checkpoint["config"])[0]))
    labels = splits["test"][1]
    encoder = ex.load_student(run, "learned").encoder
    proxy = ex.Proxy(ex.PatchEncoder(checkpoint["side"]))
    proxy.load_state_dict(checkpoint["proxy"])
    inputs = {s: ex.encoder_codes(encoder, ex.patchify(x)) for s, (x, _) in splits.items()}
    target = {s: ex.proxy_codes(proxy, ex.patchify(x))[2] for s, (x, _) in splits.items()}
    sender = c.load_bank(run / "learned-stage1.npz", 32)
    head = Classifier.from_pack(run / "learned-stage3.npz", Vt=-1.0, N=1)

    def accuracy(slots):
        return c.agreement(head.read(slots)[..., 0], labels)

    stage1, stage2 = (Classifier.from_pack(run / f"learned-stage{i}.npz") for i in (1, 2))
    one_hot = ex.lane_codes(stage2, ex.lane_codes(stage1, inputs["test"], 32), 16)
    results = dict(chapter8_chain=dict(agreement=c.agreement(one_hot, target["test"]), accuracy=accuracy(one_hot)))
    print("Chapter 8 chain:", results["chapter8_chain"], flush=True)

    g = torch.Generator().manual_seed(c.SEED)
    for arm in args.arms:
        cut = signed_sweep if arm == "signed" else (lambda b, a, g: sweep(b, a, c.T, generator=g, T_dev=c.T_DEV))
        dwell = {s: dwell_from_trip(torch.cat([cut(sender, b, g) for b in a.split(2000)]), c.T)
                 for s, a in inputs.items()}
        for gain in ((4.0, 0.5) if arm == "signed" else (4.0,)):
            rx = DwellClassifier(16, 32, 16, num_groups=16, init="medium", seed=c.SEED, Vt=-1.0, N=1,
                                 noise=NoiseParams(v_cmp=c.V_CMP))
            r = c.teach(rx, dwell, target, gain, 256, tag=f"{arm} gain {gain}")
            d = dwell["test"]
            clean = rx.read_dwell(d, c.T, gain=gain)[..., 0]
            noisy = rx.read_dwell_sampled(d, c.T, c.T_DEV, generator=g, gain=gain)[..., 0]
            r.update(agreement=c.agreement(clean, target["test"]), agreement_noisy=c.agreement(noisy, target["test"]),
                     accuracy=accuracy(clean), accuracy_noisy=accuracy(noisy),
                     active_lines=(d > 0).sum((1, 2)).double().mean().item())
            if arm == "exact":
                s = torch.Generator().manual_seed(c.SEED + 7)
                spread = 1 + 0.3 * (2 * torch.rand(16, 16, generator=s, dtype=torch.float64) - 1)
                under = rx.read_dwell(d, c.T, gain=gain, lane_gain=spread)[..., 0]
                r["agreement_read_under_30pct_spread"] = c.agreement(under, target["test"])
            results[f"{arm} gain {gain}"] = r
            print(f"{arm} gain {gain}:", {k: round(v, 4) for k, v in r.items() if k != "curve"}, flush=True)
            c.save("chain", results)


if __name__ == "__main__":
    main()
