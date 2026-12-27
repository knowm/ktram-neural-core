"""Shared pieces: the magnitude task, the timing codes, teaching, scoring, and result files.

The magnitude task: 64 Gaussian input dimensions, each on two lines for its sign, and a fixed
random linear teacher with 16 WTA Groups of 16 lanes. The target is the winner of each group.
Every dimension is on in every frame, so which lines are on says almost nothing about the
answer and only their magnitudes do.
"""

import json
import pathlib
import sys

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from ktram_neural_core.torch import NoiseParams  # noqa: E402
from ktram_neural_core.torch.timed import (  # noqa: E402
    DwellClassifier, dwell_from_trip, encode_float, order_dwell)

SEED = 0
T = 64                    # ramp steps per frame
T_DEV = 0.02              # device read-noise gain
V_CMP = 200e-6            # comparator noise, volts, on a 50 mV read
D, SCALE = 64, 3.0        # input dimensions; the value encoded as a full-frame dwell
SIZES = dict(train=20000, val=2000, test=2000)
EPOCHS = 10


def task(k=D):
    """(x, target) per split, each sample keeping its k largest-magnitude dimensions."""
    g = torch.Generator().manual_seed(SEED)
    x = {s: torch.randn(n, D, generator=g) for s, n in SIZES.items()}
    teacher = torch.randn(256, D, generator=g) / 8
    if k < D:
        x = {s: v * torch.zeros_like(v).scatter_(1, v.abs().topk(k, dim=1).indices, 1.0)
             for s, v in x.items()}
    target = {s: (v @ teacher.T).reshape(-1, 16, 16).argmax(-1) for s, v in x.items()}
    return x, target


def codes(x):
    """The four timing codes of the same inputs, as dwell per split."""
    trips = {s: encode_float(v, T, SCALE) for s, v in x.items()}
    return {"full": {s: dwell_from_trip(t, T) for s, t in trips.items()},
            "16 levels": {s: dwell_from_trip(t, T, 4) for s, t in trips.items()},
            "order only": {s: order_dwell(t) for s, t in trips.items()},
            "set only": {s: dwell_from_trip(t, T, T) for s, t in trips.items()}}


def new_receiver():
    """16 WTA Groups of 16 lanes over 128 unit crossbars at one layer index. Vt = -1 with
    N = 1 reads out each group's winner."""
    return DwellClassifier(16, 2 * D, 1, num_groups=16, init="medium", seed=SEED, Vt=-1.0, N=1,
                           noise=NoiseParams(v_cmp=V_CMP))


def agreement(out, target):
    return (out == target).double().mean().item()


def teach(rx, dwell, target, gain, batch, epochs=EPOCHS, tag=None, **write):
    """Teach with `adapt_dwell`; keep the epoch with the best validation agreement."""
    g = torch.Generator().manual_seed(SEED)
    best, best_state, best_epoch, curve = -1.0, None, None, []
    for epoch in range(epochs):
        for b in torch.randperm(len(dwell["train"]), generator=g).split(batch):
            rx.adapt_dwell(dwell["train"][b], target["train"][b], T, gain=gain, **write)
        a = agreement(rx.read_dwell(dwell["val"], T, gain=gain)[..., 0], target["val"])
        curve.append(a)
        if tag:
            print(f"  {tag} epoch {epoch + 1}: validation {a:.4f}", flush=True)
        if a > best:
            best, best_epoch = a, epoch + 1
            best_state = {k: v.clone() for k, v in rx.state_dict().items()}
    rx.load_state_dict(best_state)
    return dict(val=best, selected_epoch=best_epoch, curve=curve)


def noise_at(position):
    """The read-noise generator for one test read. Each read has a fixed position in one seeded
    stream, so an arm gives the same number whether it runs alone or with the others."""
    g = torch.Generator().manual_seed(SEED + 1)
    for _ in range(position):
        torch.randn(SIZES["test"], 16, 16, generator=g, dtype=torch.float64)
    return g


def best_gain(dwell, target, gains, batch, position, **write):
    """Teach one fresh receiver per gain, select the gain on validation, report its test reads."""
    runs = []
    for i, gain in enumerate(gains):
        rx = new_receiver()
        r = dict(gain=gain, **teach(rx, dwell, target, gain, batch, **write))
        noisy = rx.read_dwell_sampled(dwell["test"], T, T_DEV, generator=noise_at(position + i), gain=gain)
        y, _ = rx.read_dwell_y(dwell["test"], T, gain=gain)
        r.update(test=agreement(rx.read_dwell(dwell["test"], T, gain=gain)[..., 0], target["test"]),
                 test_noisy=agreement(noisy[..., 0], target["test"]),
                 swing_p99=y.abs().flatten().quantile(0.99).item())
        runs.append(r)
    return max(runs, key=lambda r: r["val"])          # ties keep the smaller gain


# ----- floating-point references -----

def float_linear(x, target):
    """The ceiling: a linear layer per group on (x+, x-), trained by Adam."""
    xs = {s: torch.stack([v.clamp(min=0), (-v).clamp(min=0)], -1).reshape(len(v), -1) for s, v in x.items()}
    g = torch.Generator().manual_seed(SEED)
    w = torch.zeros(16, 2 * D, 16, requires_grad=True)
    b = torch.zeros(16, 16, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=1e-2)

    def logits(z):
        return torch.einsum("bi,mij->bmj", z, w) + b

    best, state = -1.0, None
    for _ in range(30):
        for i in torch.randperm(len(xs["train"]), generator=g).split(256):
            loss = F.cross_entropy(logits(xs["train"][i]).reshape(-1, 16), target["train"][i].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            a = agreement(logits(xs["val"]).argmax(-1), target["val"])
        if a > best:
            best, state = a, (w.detach().clone(), b.detach().clone())
    w.data, b.data = state
    with torch.no_grad():
        return dict(val=best, test=agreement(logits(xs["test"]).argmax(-1), target["test"]))


def perceptron(x, target, eta, sign_update):
    """A perceptron per group that reads with x and, on a miss, updates with sign(x) (what one
    pulse per active line can do) or with x."""
    g = torch.Generator().manual_seed(SEED)
    w = torch.zeros(16, D, 16)
    best, state = -1.0, None
    for _ in range(EPOCHS):
        for i in torch.randperm(len(x["train"]), generator=g):
            f, t = x["train"][i], target["train"][i]
            p = torch.einsum("i,mij->mj", f, w).argmax(-1)
            u = f.sign() if sign_update else f
            for m in torch.nonzero(p != t).flatten().tolist():
                w[m, :, t[m]] += eta * u
                w[m, :, p[m]] -= eta * u
        a = agreement(torch.einsum("bi,mij->bmj", x["val"], w).argmax(-1), target["val"])
        if a > best:
            best, state = a, w.clone()
    return dict(val=best, test=agreement(torch.einsum("bi,mij->bmj", x["test"], state).argmax(-1), target["test"]))


# ----- the Chapter 8 chain, the sender of gain_sweep.py and chain.py -----

def add_chain_arguments(parser):
    parser.add_argument("--run", type=pathlib.Path, default=None,
                        help="a completed Fashion-MNIST run directory of ../mlp-assimilation/experiment.py "
                             "(default: the newest one under its figures/)")
    parser.add_argument("--threads", type=int, default=2)


def chain_run(path):
    """The run directory and Chapter 8's `experiment` module."""
    example = HERE.parent / "mlp-assimilation"
    if path is None:
        found = [p.parent for p in example.glob("figures/fashion-mnist-*/results.json")]
        if not found:
            raise SystemExit("No Chapter 8 run found. Run ../mlp-assimilation/experiment.py first, or pass --run.")
        path = max(found, key=lambda p: p.stat().st_mtime)
    sys.path.insert(0, str(example))
    import experiment
    return path, experiment


def load_bank(path, groups, **kw):
    """A packed Chapter 8 bank as WTA Groups of 16 lanes, read behind a 200 uV comparator."""
    noise = DwellClassifier.from_pack(path).noise.state()
    noise["v_read"] = noise.pop("v_fflv")
    noise["v_cmp"] = V_CMP
    keep = ("a_thermal_unit", "a_flicker_unit", "sqrt_ref_m", "flicker_ln_ref", "ref_pw", "read_pw", "v_read", "v_cmp")
    return DwellClassifier.from_pack_grouped(path, groups, 16, noise=NoiseParams(**{k: noise[k] for k in keep}), **kw)


# ----- result files -----

def save(name, results):
    """Merge into figures/<name>.json, so a script can be run one part at a time."""
    path = HERE / "figures" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(results)
    path.write_text(json.dumps(old, indent=1) + "\n")
