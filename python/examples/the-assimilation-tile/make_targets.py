"""Write targets.pt, the weights that memristor.py teaches, from SmolLM2-360M.

The file is already in this folder; run this only to rebuild it. It converts the query matrix of
layer 3 with a short calibration (2 rows, 5 refit steps), puts it on the byte grid and picks random
blocks: one block of one input slice and a few neighbouring outputs per page. Needs the SmolLM2-360M
download. Another machine or library version can give weights that differ in the last byte step.

    python make_targets.py --out targets-new.pt
"""
import argparse
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import models  # noqa: E402
import modules  # noqa: E402
import tile  # noqa: E402

OUTPUTS = {1: 16, 2: 16, 4: 4, 8: 2}          # signed outputs per page for each unit crossbar size
SEEDS = {1: (0, 1, 2), 2: (0,), 4: (0,), 8: (0,)}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--data", type=pathlib.Path, default=HERE / "data")
    a = p.parse_args()
    m = models.load("smollm2-360m", torch.device("cpu"), a.data / "smollm2-360m")
    layer = modules.get_module(m.model, m.matrices(3)["q_proj"])
    kept = {}
    layer.register_forward_hook(lambda _, inp, out: kept.setdefault(which, []).append((m.select(inp[0]), m.select(out))))
    for which, rows in (("calib", 2), ("hold", 1)):
        for b in m.batches(which, rows):
            m.run(b)
    (xc, yc), (xh, yh) = ([torch.cat(t) for t in zip(*kept[w])] for w in ("calib", "hold"))
    keep = yc.norm(dim=-1) <= 50 * yc.norm(dim=-1).median()
    tb, _ = tile.convert("q_proj", layer.weight.float(), xc[keep], yc[keep], xh, yh, gains=(32.0, 64.0), iters=5)
    grid = (tb.W0 / tb.limits()[:, None] * tile.GMAX).round().clamp(-tile.DMAX, tile.DMAX).transpose(1, 2).to(torch.int16)
    targets = {}
    for n, seeds in SEEDS.items():
        for seed in seeds:
            gen = torch.Generator().manual_seed(seed)
            weights, scale = [], []
            for _ in range(n * n):
                s = int(torch.randint(len(grid) - 1, (1,), generator=gen))                    # not the last, padded slice
                o = int(torch.randint(grid.shape[1] - OUTPUTS[n], (1,), generator=gen))
                weights.append(grid[s, o:o + OUTPUTS[n]])
                scale.append(tb.fs[s, o:o + OUTPUTS[n]])
            targets[f"{n}x{n}-seed{seed}"] = dict(weights=torch.stack(weights), scale=torch.stack(scale), gain=tb.gain)
    torch.save(targets, a.out)
    old = torch.load(HERE / "targets.pt")
    off = max((targets[k]["weights"].int() - old[k]["weights"].int()).abs().max().item() for k in old)
    print(f"wrote {a.out}; largest difference from targets.pt: {off} byte steps")


if __name__ == "__main__":
    main()
