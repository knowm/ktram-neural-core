"""Input sparsity on the magnitude task (Figure 5): keep the top k of 64 dimensions per frame.

The gain scales as 64 / k so the output swing tracks the active count.
"""

import argparse

import torch

import common as c

ACTIVE = (64, 32, 16, 8, 4)
CODES = ("full", "16 levels", "order only", "set only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, nargs="+", choices=ACTIVE, default=list(ACTIVE))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for k in args.k:
        x, target = c.task(k)
        dwell = c.codes(x)
        gains = [g * 64 / k for g in (2.0, 4.0, 8.0)]
        r = dict(float_linear=c.float_linear(x, target),
                 perceptron_update_sign_x=c.perceptron(x, target, 0.01, sign_update=True), lanes=[])
        print(f"k={k}: float linear {r['float_linear']['test']:.4f}, one-pulse perceptron "
              f"{r['perceptron_update_sign_x']['test']:.4f}", flush=True)
        # Batch 256 is run on the full-resolution code only, for the batch-update comparison.
        for code, batch in [("full", 256)] + [(name, 16) for name in CODES]:
            position = 24 * ACTIVE.index(k) + 6 * CODES.index(code) + (3 if batch == 16 else 0)
            b = c.best_gain(dwell[code], target, gains, batch, position)
            r["lanes"].append(dict(code=code, batch=batch, **b))
            print(f"  {code:10s} batch {batch:3d}: gain {b['gain']:.0f}  test {b['test']:.4f}  "
                  f"noisy {b['test_noisy']:.4f}", flush=True)
        c.save("sparsity", {str(k): r})


if __name__ == "__main__":
    main()
