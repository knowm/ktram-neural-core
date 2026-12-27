"""The whole path on a small random matrix: convert, teach on lanes, read back clean and with noise.

No model and no download. The matrix has 96 outputs and 192 inputs, so it takes two tiles, the second
half empty. It runs in under a minute on a CPU and shows that every step works. Its numbers say
nothing about a real model.

    python smoke.py
"""
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import teach  # noqa: E402
import tile  # noqa: E402

TOKENS = 12288


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    t0 = time.time()
    gen = torch.Generator().manual_seed(0)
    weight = torch.randn(96, 192, generator=gen) / 192 ** 0.5
    mix = torch.eye(192) + 0.3 * torch.randn(192, 192, generator=gen) / 192 ** 0.5     # correlated inputs with a mean
    x = torch.randn(4096 + 512 + TOKENS, 192, generator=gen) @ mix + 0.2
    calib, hold, stream = x.split([4096, 512, TOKENS])
    tb, _ = tile.convert("random", weight, calib, calib @ weight.T, hold, hold @ weight.T, gains=(32.0, 64.0), iters=50)
    held = teach.Hold(tb, hold, "cpu")
    t = teach.Teacher(tb, held, gates=[8, 16], tolerance=2, dev="cpu")
    start = held.error(t.arms[16])["bank_error"]
    for i, part in enumerate(stream.split(2048)):
        t.feed(part)
        if i == 0:
            t.choose()
    r = t.result()
    clean, noisy = r["clean"]["bank_error"], r["noisy"]["bank_error"]
    print(f"bank error against the float stand-in: {start:.3f} untaught, {clean:.4f} taught, {noisy:.4f} with read noise ({time.time() - t0:.0f}s)")
    out = HERE / "figures" / "smoke.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(untaught=start, **r), indent=1) + "\n")
    if not clean < 0.05:
        raise SystemExit("FAILED: teaching did not lower the bank error to 0.05")


if __name__ == "__main__":
    main()
