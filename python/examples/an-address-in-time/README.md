# An Address in Time

Companion to [Chapter 9: An Address in Time](https://knowm.ai/blog/an-address-in-time/).

A kT-RAM bank emits the addresses of its active lanes, and the time each address arrives encodes
the lane's magnitude. These scripts turn that timing into dwell, let a receiving bank integrate it
into a weighted sum, and teach the receiver with one pulse per active line. The library code is
[`ktram_neural_core.torch.timed`](../../ktram_neural_core/torch/timed/); its section in the
[architecture document](../../../docs/architecture.md) describes the sender sweep and the dwell
receiver. These are emulator experiments with one random seed, not hardware measurements.

## Run from a checkout

From the repository root, in a Python environment:

```bash
python -m pip install -e './python[torch,examples]'
cd python/examples/an-address-in-time

python batch_and_write.py     # Figure 4 and the floating-point references, about 12 minutes
python sparsity.py            # Figure 5, about 30 minutes; --k 64 runs one sparsity level
python device_pulse.py        # the MSS and RS device check, seconds
python figures.py             # Figures 1 to 5 from your results or the recorded run
```

Three scripts use the banks taught in Chapter 8. Run that experiment once (about 26 minutes, and a
Fashion-MNIST download on first use), then:

```bash
python ../mlp-assimilation/experiment.py

python timing_resolution.py   # Figure 2 and the timing limits, about 4 minutes
python gain_sweep.py          # Figure 3, capacitor spread and leakage, under a minute
python chain.py               # a stage-2 bank taught from stage-1 timing, about 5 minutes
```

All three take the newest Fashion-MNIST run under `../mlp-assimilation/figures/`, or the one passed
with `--run`. Times are for two CPU threads. Results go to the ignored `figures/` directory.

## What each script reproduces

| script | chapter section | numbers |
|---|---|---|
| `timing_resolution.py` | Timing resolution and its limits | Figure 2; Figure 2; r² of 0.998 at 16 ramp steps and 0.9998 at 64; agreement behind the comparator; the trip-step error up to 256 steps; the geometric ramp and the averaging divider |
| `gain_sweep.py` | Signal swing must be large enough for the comparator | Figure 3; the clean read unchanged over a 64-fold gain range; 1% and 3% leakage |
| `chain.py` | One write pulse per active line is enough | 0.845 agreement and 0.849 accuracy; the signed sweep that turns every line on and cannot be taught; the 0.002 cost of ±30% capacitor spread |
| `batch_and_write.py` | One write pulse per active line is enough | Figure 4; 0.37 at batch 256, 0.74 at batch 16, 0.75 at batch 1; the full-resolution write that drives every synapse to its minimum; the references 0.886, 0.902 and 0.938 |
| `device_pulse.py` | One write pulse per active line is enough | the MSS and RS response to a write held for the dwell |
| `sparsity.py` | Sparsity | Figure 5, both panels; batch 256 against batch 16 |

## The magnitude task

Inputs are 64 Gaussian dimensions, each on two lines, one for its positive part and one for its
negative part. A fixed random linear teacher drives 16 WTA Groups of 16 lanes, and the target is
the winner of each group. Every dimension is on in every frame, so the identities of the active
inputs say almost nothing about the answer. There are 20,000 training, 2,000 validation and 2,000
test frames. Teaching runs ten epochs. Validation selects the epoch and the receiver's gain, and
the test set is read once per arm.

Reads marked noisy use the device noise gain 0.02 and a 200 µV comparator on a 50 mV read. The
library's default comparator is 300 µV, so the scripts set the level explicitly.

## Recorded run

`reference-run.json` holds the complete output of the six experiment scripts. The
chapter's experiments ran on an earlier copy of this code, and the recorded run was checked
against their saved results:

- Every noise-free test number is identical: 45 in `gain_sweep.py`, 7 in `chain.py`, 13 in
  `batch_and_write.py` and 25 in `sparsity.py`. The selected gains are identical too.
- The noisy numbers of `batch_and_write.py` and `sparsity.py` are identical, all 38. Those of the
  full-resolution code in `gain_sweep.py` are identical, all 15.
- The other noisy numbers use a different stretch of the random stream, because arms that are not
  in the chapter were dropped. The largest difference is 0.004 in `gain_sweep.py` and 0.006 in
  `chain.py`, the latter on the signed sweep, which reads at chance.
- The floating-point references agree to seven decimal places, and the device check to 0.003.

Test agreement on the magnitude task, without read noise, one pulse per active line:

| write | batch 256 | batch 64 | batch 16 | batch 1 |
|---|---:|---:|---:|---:|
| one pulse per active line | 0.374 | 0.725 | 0.744 | 0.748 |
| dwell-proportional, up to 2 pulses | 0.214 | 0.716 | 0.729 | |
| dwell-proportional, up to 4 pulses | 0.123 | 0.672 | 0.698 | |
| dwell-proportional, up to 8 pulses | 0.075 | 0.505 | 0.636 | |

The same task with only the largest `k` inputs kept, at batch 16 (without noise / with noise):

| k | float linear | one-pulse perceptron | full timing | 16 levels | order only | identities only | full timing, batch 256 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.938 | 0.887 | 0.744 / 0.660 | 0.745 / 0.737 | 0.694 / 0.692 | 0.407 / 0.402 | 0.374 / 0.346 |
| 32 | 0.940 | 0.898 | 0.778 / 0.774 | 0.777 / 0.775 | 0.695 / 0.610 | 0.624 / 0.624 | 0.745 / 0.742 |
| 16 | 0.941 | 0.900 | 0.785 / 0.779 | 0.786 / 0.783 | 0.663 / 0.373 | 0.696 / 0.694 | 0.780 / 0.749 |
| 8 | 0.939 | 0.901 | 0.795 / 0.791 | 0.793 / 0.788 | 0.642 / 0.206 | 0.742 / 0.740 | 0.793 / 0.790 |
| 4 | 0.939 | 0.902 | 0.799 / 0.790 | 0.798 / 0.791 | 0.643 / 0.118 | 0.763 / 0.760 | 0.800 / 0.790 |

The Chapter 8 chain, with a fresh stage-2 bank taught from stage-1 timing:

| receiver | stage-2 agreement | end-to-end accuracy |
|---|---:|---:|
| Chapter 8's own stage-2 bank, one-hot input | 0.844 | 0.849 |
| taught on dwell | 0.845 | 0.849 |
| the same bank read under ±30% capacitor spread | 0.843 | |
| taught on a signed sweep, all 512 lines on | 0.068 | 0.098 |

The ±30% spread is applied to the taught bank's reads. `adapt_dwell` does not take a spread, so
the teaching step itself does not see it.

`timing_resolution.py`, `chain.py` and `gain_sweep.py` depend on the Chapter 8 banks you taught. A run with other library
versions or thread counts can give slightly different banks and therefore slightly different
numbers. The recorded run used the banks of the chapter.

`timing_resolution.py` was also checked against the chapter's saved study:

- With the study's noise stream replayed, the trip-step errors are identical, and so are the
  scores of the Chapter 8 bank, the Gaussian set and the one-strong-lane set, to within 0.000001.
- The script gives each sweep its own noise stream, so its noisy numbers differ from the study's.
  On those three sources the largest difference is 0.004 in agreement and 0.001 in r².
- The study drew its Laplace set from an unseeded stream, which cannot be repeated. The script
  seeds that set, and its numbers differ by at most 0.008 in agreement and 0.005 in r².
- Behind the comparator at 64 steps, the recorded run reads 99.5% for the timing code and 99.6%
  for the floating-point outputs. The chapter gives 99.5% and 99.7%. The first-passage bias at
  64 steps reads 0.011 steps against the chapter's 0.012.
- The script reports the trip-step error. The chapter's figure of about 80 distinguishable
  levels is a reading of that error, and no script computes it.

Figure 2's coarse timing rounds the trip up to a grid of `s` steps and holds the unit on for
`T - tick + 1` clocks, as the study did. The library's `dwell_from_trip(trip, T, s)`, which the
other scripts use for 16 levels, holds it `s - 1` clocks longer. The two agree at full
resolution. With the library's form, the dense sources read lower at coarse resolution: 0.88 to
0.92 at 16 levels instead of 0.90 to 0.93.

The device check covers the pulse response only. Teaching with the dwell-proportional write was
run on the byte device, not on the MSS or RS models.

## Not included

- **The Qwen3-0.6B motivation.** The attention and feed-forward tests the chapter opens with need
  a GPU and belong to the later chapters.
