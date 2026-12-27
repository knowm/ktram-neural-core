"""Batch size against write strength on the magnitude task (Figure 4), with float references.

Parts: `write` teaches with one pulse per active line and with dwell-proportional writes of up
to 2, 4 and 8 pulses per frame, at batches of 16, 64 and 256. `serial` is the one-pulse write at
batch 1. `drain` applies the full-resolution dwell write to 4096 frames. `float` is the references.
"""

import argparse

import torch

import common as c

GAINS = (2.0, 4.0, 8.0)
PULSES, BATCHES = (8, 4, 2, 1), (16, 64, 256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", nargs="+", choices=("float", "drain", "write", "serial"),
                        default=["float", "drain", "write", "serial"])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    x, target = c.task()
    dwell = c.codes(x)["full"]

    if "float" in args.parts:
        refs = dict(adam=c.float_linear(x, target),
                    perceptron_update_x=c.perceptron(x, target, 0.1, sign_update=False),
                    perceptron_update_sign_x=c.perceptron(x, target, 0.003, sign_update=True))
        for name, r in refs.items():
            print(f"{name}: test {r['test']:.4f}", flush=True)
        c.save("batch_and_write", {"float": refs})

    if "drain" in args.parts:
        rx = c.new_receiver()
        for d, t in zip(dwell["train"][:4096].split(256), target["train"][:4096].split(256)):
            rx.adapt_dwell(d, t, c.T, gain=4.0, write="dwell", tick=1)
        w = torch.stack([rx.ga, rx.gb])
        at_floor = (w == 1).double().mean().item()
        print(f"full-resolution dwell write, 4096 frames at batch 256: {at_floor:.4f} of conductances at the minimum", flush=True)
        c.save("batch_and_write", dict(full_resolution_write_fraction_at_minimum=at_floor))

    if "write" in args.parts:
        rows = []
        for i, pulses in enumerate(PULSES):
            write = dict(write="frame") if pulses == 1 else dict(write="dwell", tick=c.T // pulses)
            for j, batch in enumerate(BATCHES):
                r = c.best_gain(dwell, target, GAINS, batch, 9 * i + 3 * j, **write)
                rows.append(dict(pulses=pulses, batch=batch, **r))
                print(f"up to {pulses} pulses, batch {batch:3d}: gain {r['gain']:.0f}  test {r['test']:.4f}  "
                      f"noisy {r['test_noisy']:.4f}", flush=True)
                c.save("batch_and_write", dict(write=rows))

    if "serial" in args.parts:
        r = c.best_gain(dwell, target, (8.0,), 1, 5)
        print(f"one pulse, batch 1: test {r['test']:.4f}  noisy {r['test_noisy']:.4f}", flush=True)
        c.save("batch_and_write", dict(serial=r))


if __name__ == "__main__":
    main()
