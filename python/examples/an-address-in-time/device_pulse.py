"""How the MSS and RS device models respond to a write held for d clocks.

Averages the conductance change of one pulse of width d clocks, and of d one-clock pulses, over
2000 devices from the mid state, relative to d times the one-clock change.
"""

import numpy as np

import common as c
from ktram_neural_core.core import MODEL_DEFAULTS
from ktram_neural_core.models import MSSDevice, RSDevice

CLOCKS, DEVICES = (1, 4, 16, 32, 64), 2000


def main():
    results = {}
    for name, cls in (("mss", MSSDevice), ("rs", RSDevice)):
        v, pw = MODEL_DEFAULTS[name]["fwd"], MODEL_DEFAULTS[name]["pw"]
        rng = np.random.default_rng(0)
        mean = {}
        for d in CLOCKS:
            change = np.zeros(2)
            for _ in range(DEVICES):
                one, many = cls.create(0.5, 0.0, rng), cls.create(0.5, 0.0, rng)
                start = one.g(), many.g()
                one.drive(v, d * pw)
                for _ in range(d):
                    many.drive(v, pw)
                change += (one.g() - start[0], many.g() - start[1])
            mean[d] = change / DEVICES
        results[name] = {d: dict(one_pulse=m[0] / mean[1][0] / d, d_pulses=m[1] / mean[1][1] / d) for d, m in mean.items()}
        for d, r in results[name].items():
            print(f"{name} {d:2d} clocks: one pulse {r['one_pulse']:.3f} of linear, {d} pulses {r['d_pulses']:.3f}", flush=True)
    c.save("device_pulse", results)


if __name__ == "__main__":
    main()
