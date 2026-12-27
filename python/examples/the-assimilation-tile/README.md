# The Assimilation Generation Tile

Companion to [Chapter 11: The Assimilation Generation Tile](https://knowm.ai/blog/the-assimilation-tile/).

The assimilation tile is a block of 256 lines by 256 lanes that holds a 128 by 128 piece of any weight
matrix. The chapter converts two layers of thirteen models into this format, teaches them on emulated
lanes with the gated write, and then teaches small banks and unit crossbars on a memristor model. These
scripts hold the conversion, the teaching and the device loops. The timed read, the noise law and the
device models are the library's:
[`ktram_neural_core.torch.timed`](../../ktram_neural_core/torch/timed/) and
[`ktram_neural_core.models`](../../ktram_neural_core/models/). Everything here is emulation, not a
hardware measurement.

## Run from a checkout

From the repository root, in a Python environment:

```bash
python -m pip install -e './python[torch,examples]'
cd python/examples/the-assimilation-tile

python check.py               # this folder's vectorized code against the library, seconds
python smoke.py               # convert, teach and read a small random matrix, seconds
python memristor.py           # the symmetric pair on the MSS device, about 3 minutes
```

None of these downloads anything. The model runs need more packages:

```bash
python -m pip install transformers datasets        # language models
python -m pip install torchvision                  # ViT-B/16, ResNet-18, MobileNetV2 (with transformers for ViT)

python run_model.py --list                         # the chapter's runs and their settings
python run_model.py --chapter smollm2-360m         # one of them, on a CUDA GPU
```

A model run downloads the pretrained model from Hugging Face or torchvision, and WikiText-2 or
Imagenette. The chapter's runs used one GPU and up to 100 minutes of teaching each. The widest models,
BitNet and Llama, need more than 40 GB of GPU memory. The code also runs on a CPU, where a small case is
practical. This one takes about 6 minutes with 4 threads:

```bash
python run_model.py --model smollm2-360m --layers 16 --banks k_proj o_proj --gains 32 64 \
    --refit-steps 50 --calib-rows 8 --hold-rows 1 --n-val 2 --gates 4 16 \
    --pilot-rows 4 --teach-rows 8 --eval-rows 4 --name small
```

Results go to the ignored `figures/` directory and data to the ignored `data/` directory.

## What each script reproduces

| script | chapter section | numbers | needs |
|---|---|---|---|
| `run_model.py --chapter NAME --standins-only` | Conversion results | Figure 1: float stand-ins against 4-bit and 6-bit rounding | a model download; a GPU for the larger models |
| `run_model.py --chapter NAME` | Lane results; The output banks; BitNet; Two open layers | Figure 2 and the table of lane results | a CUDA GPU and a model download |
| `run_model.py`, commands below | Gate width and tolerance band | Figure 3 | a CUDA GPU and a model download |
| `memristor.py` | A teaching routine for the memristor model | bank error 0.0013 over three seeds at 0.13 pulses per lane per token; the gated write's 0.0019 on the byte device | CPU, minutes |
| `memristor.py --n N --lines v3` | Unit crossbars on the memristor model | 0.0013 at 2 by 2, 0.0018 at 4 by 4, and 8 by 8 equal to a selected pair (`--lines selected`) | CPU, 15 to 70 minutes each |
| `memristor.py --device byte-profile` | A congruent byte device | 0.0012 against the MSS device's 0.0013 | CPU, minutes |
| `generation.py` | One routine for assimilation and generation | 40%, 34% and 17% of masked symbols | CPU, a minute, and a CHILL ZEN file |

The other files: `tile.py` is the tile format and the conversion, `lanes.py` the bank on lanes and the
gated write, `teach.py` the teaching loop, `modules.py` and `models.py` the PyTorch side, and
`make_targets.py` rebuilds `targets.pt`.

Figure 3 teaches one bank, the attention output of Llama-3.2-1B's layer 8, on 96 rows of 1,024 tokens:

```bash
python run_model.py --chapter llama-3.2-1b --layers 8 --banks o_proj --pilot-rows 96 --teach-rows 96 \
    --out-gates 4 8 16 32 --out-tolerance 2 --name llama-gate       # left panel; every gate width taught to the end
python run_model.py --chapter llama-3.2-1b --layers 8 --banks o_proj --pilot-rows 96 --teach-rows 96 \
    --out-gates 16 --out-tolerance 4 --name llama-tolerance-4       # right panel; repeat for 1, 2, 3 and 6
```

The chapter's point at a gate width of 4 lines (0.147) was taught with a tolerance of 1 level. The other
gate widths used 2.

`generation.py` reads the image codes of [CHILL ZEN](https://github.com/knowm/CHILL-ZEN). Its
`make artifacts` step writes `artifacts/backbone-codes.pt`:

```bash
python generation.py --codes PATH/TO/CHILL-ZEN/artifacts/backbone-codes.pt
```

## The path of one bank

1. `tile.convert` subtracts the mean input, rescales and rotates each slice of 128 inputs, and codes the
   result as 0 to 128 dwell ticks. It sets a readout scale for each output and refits the weights by least
   squares inside the range a lane can hold. It tries gains of 16, 32, 64 and 128 and keeps the best on
   held-out tokens. The result, read in floating point, is the **float stand-in**.
2. `lanes.targets` gives every lane a target level for each token, from the stand-in's own readout.
3. `lanes.adapt` is the gated write. It reads the whole token at low voltage, then drives FF and one of RH,
   RL or RF on the token's longest-dwell lines. The **gate width** is the number of those lines. The
   **tolerance** is how many levels a lane may miss its target before it gets RH or RL.
4. `modules.LanesLinear` puts the taught bank in the model, and the whole model is scored against its
   original.

Two details matter for the numbers and are easy to miss:

- **Position 0.** The first token of a window has unusual activations in many language models. For each
  layer, the run scores the stand-ins with and without a stored constant in place of the output at
  position 0, and keeps the better choice. The choice is made on the same 48 validation windows as the
  final score. It is large in some models. Pythia-1B's stand-ins score KL 0.0263 when position 0 is
  computed in both layers and 0.0004 with the stored constant in layer 8. `chapter11.json` lists both.
- **The always-on line.** The last slice of every bank has a 257th line that is on for the whole frame. It
  has no target of its own, but it takes part in the read and the writes.

## Results of the chapter's GPU runs

These are quoted from the chapter's runs. The lane results were **not rerun** with this code.
`chapter11.json` holds them with the settings of each run, and for every bank its gain, gate width,
token count and bank error.

KL of the whole model with both layers replaced:

| run | layers | float stand-in | rounded to 6 bits | rounded to 4 bits | on lanes | on lanes, read noise |
|---|---|---:|---:|---:|---:|---:|
| `qwen3-0.6b` | 0, 14 | 0.00043 | 0.0040 | 0.0661 | 0.0095 | 0.0108 |
| `qwen3-1.7b` | 0, 14 | 0.00034 | 0.0029 | 0.0554 | 0.0070 | 0.0076 |
| `llama-3.2-1b` | 0, 8 | 0.00033 | 0.0030 | 0.0948 | 0.0064 | 0.0074 |
| `smollm2-360m` | 0, 16 | 0.00025 | 0.0015 | 0.0335 | 1.078 | 1.207 |
| `olmo-2-1b` | 0, 8 | 0.00033 | 0.0013 | 0.0260 | 0.0117 | 0.0131 |
| `pythia-1b` | 0, 8 | 0.00044 | 0.0012 | 0.0216 | 0.0024 | 0.0026 |
| `gpt2-medium` | 0, 12 | 0.00026 | 0.00071 | 0.0125 | 0.0038 | 0.0040 |
| `lfm2-350m` | 0, 8 | 0.0011 | 0.0042 | 0.0776 | 0.0125 | 0.0137 |
| `bitnet-2b` | 0, 15 | 0.0025 | 0.0019 | 0.0018 | 0.0039 | 0.0042 |
| `mamba-130m` | 0, 12 | 0.0016 | 0.0026 | 0.177 | 0.0080 | 0.0081 |
| `vit-b16` | 0, 6 | 0.00009 | 0.00061 | 0.0129 | 0.0078 | 0.0084 |
| `resnet18` | 2, 4 | 0.00017 | 0.0075 | 0.215 | 0.0030 | 0.0032 |
| `mobilenetv2` | 8, 14 | 0.0013 | 0.0030 | 0.0752 | 0.246 | 0.257 |

- The conversion was rerun here on a CPU for two models. SmolLM2-360M's stand-ins score KL 0.00025, the
  same as the table, and Mamba-130m's score 0.0015 against 0.0016. Each run took 18 to 36 minutes. The scores
  are in `reference-run.json`.
- The `smollm2-360m-short-windows` run teaches SmolLM2's layer 0 again with 16-token windows added. It
  scores KL 0.155 with clean reads. `mobilenetv2-gain64` teaches MobileNetV2's block 14 at a fixed gain of
  64 and scores 0.121.
- Five runs were planned for 512 rows and stopped at a 100-minute limit: Qwen3-1.7B at 184 rows, Llama at
  116, OLMo-2 at 92, Pythia at 260 and BitNet at 196. Their settings here list the rows they reached.

## Results on the small bank

These were rerun with this code on a CPU for `reference-run.json`. The bank has 256 lines, up to 16 signed
outputs, weights from SmolLM2-360M's layer 3 and Gaussian inputs. It is a standalone loop and not the
library's lane path.

| device | unit crossbar | unselected lines | tokens per page | bank error | pulses per lane per token |
|---|---|---|---:|---:|---:|
| `mss` | one selected pair | none | 163,840 | 0.0014 / 0.0012 / 0.0013 (seeds 0, 1, 2) | 0.13 / 0.14 / 0.14 |
| `mss` | 2 by 2 | `selected` | 163,840 | 0.0013 | 0.15 |
| `mss` | 2 by 2 | `v3` | 163,840 | 0.0013 | 0.15 |
| `mss` | 2 by 2 | `floating` | 163,840 | 0.0013 | 0.15 |
| `mss` | 4 by 4 | `selected` | 81,920 | 0.0018 | 0.28 |
| `mss` | 4 by 4 | `v3` | 81,920 | 0.0018 | 0.28 |
| `mss` | 4 by 4 | `floating` | 81,920 | 0.0031 | 0.39 |
| `mss` | 8 by 8 | `selected` | 40,960 | 0.0040 | 0.53 |
| `mss` | 8 by 8 | `v3` | 40,960 | 0.0040 | 0.53 |
| `byte-profile` | one selected pair | none | 163,840 | 0.0013 / 0.0011 / 0.0012 (seeds 0, 1, 2) | 0.11 / 0.12 / 0.12 |
| `byte` | one selected pair | none | 20,480 | 0.0018 | 2.00 |
| `byte` | one selected pair | none | 163,840 | 0.0016 | 2.00 |

| rule | device | batch | masked symbols filled correctly |
|---|---|---:|---:|
| symmetric pair | `mss` | 16 | 40.3% |
| CHILL ZEN's rule | `byte` | 16 | 34.2% |
| CHILL ZEN's rule | `byte` | 256 | 36.5% |
| always the most common symbol | | | 17.4% |

- **The two routines ran on different budgets.** The chapter compares 0.0013 for the symmetric pair, after
  163,840 tokens and at a gain of 256, with 0.0019 for the gated write, after 20,480 tokens and at a gain
  of 64. At 163,840 tokens the gated write reaches 0.0016 here.
- **The gated write reads 0.0018 here and 0.0019 in the chapter.** The chapter's loop clamped a device after
  every token. This one uses `lanes.adapt`, which clamps once per batch of 4.
- **The library's MSS draw hides weak disturb.** It rounds a normal draw, so an expected count far below one
  switch gives no switch at all. At a third of the write voltage that is the usual case, and it is why `v3`
  equals `selected` exactly. A model that draws whole switch counts would show some disturb there.
- **Floating lines teach more slowly.** At 2 by 2 they reach the selected pair's bank error after 163,840
  tokens. At 4 by 4 they read 0.0031 against 0.0018 after 81,920 tokens, and the error was still falling.
- **Device spread is not modeled.** Every device has the same thresholds and switching time.
- **CHILL ZEN's rule scores 34% at the batch size of 16** used for the comparison, and 36.5% at its own batch
  size of 256.

## Checks

`check.py` compares this folder's vectorized code with the library: node values, clean and noisy ramp
levels, the conductances after hundreds of batches of gated writes, and single pulses on the device
models. `run_model.py` repeats the lane part before every run.

The scripts were rewritten from the code that produced the chapter. On one small case (two SmolLM2-360M
banks, 8,184 tokens, CPU) the two give identical stand-ins, identical conductances in all 10.5 million
devices, and identical KL. Short runs of `memristor.py` and full runs of `generation.py` also end in the
same device states as the chapter's code, except for the gated write described above.

`targets.pt` holds small blocks of SmolLM2-360M's weights on the byte grid. The model is released by
Hugging Face under the Apache 2.0 license.

## Not included

- **The 15 banks fed with real SmolLM2 activations** in "A congruent byte device".
- **The speed comparison** of the modified byte device.
- **The storage density estimates** for selectorless unit crossbars. They are an area calculation, not an
  emulator result.
- **The four explanations that failed** in "The output banks".
