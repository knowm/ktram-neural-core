# Examples

Runnable lessons for [`ktram-neural-core`](https://pypi.org/project/ktram-neural-core/).
Each folder is one lesson, with a notebook, runnable experiment, or figure script.
Shared plumbing is in `_common/`.

## Layout

```
examples/
  _common/               # shared, examples-only helpers (NOT part of the package)
    experiments.py       #   single-pair experiment helpers (execute_n, single_synapse_core, ...)
    plotting.py          #   matplotlib helpers (plot_synapse, rails)
  single-synapse/        # Milestone 1 — the canonical Synapse lesson
    synapse_review.ipynb
    figures.py
  kt-bit/                # companion to "Chapter 3b: The kT-bit Up Close"
    kt_bit.ipynb
    figures.py
  neural-lane-emulator/  # companion to "Chapter 4b: The Neural Lane Emulator"
    figures.py
  ahah-attractors/       # companion to "Chapter 5: AHaH Attractors"
    ahah_attractors.ipynb
    figures.py
  a2d-encoder/           # one-off illustration of the A2D adaptive binning
    animation.py         #   GIF of bins finding a clumpy distribution (higher bit depth)
  iris-classifier/       # benchmark — encoders + linear classifier on Iris
    benchmark.py         #   text report: our lane vs reference linear models, same encoding
    shared.py            #   shared comparison logic
    figures.py           #   blog figures (accuracy, confusion, adaptive-bin scatter)
    animation.py         #   GIF of the A2D bins adapting to the data
  rank-cut-recoder/      # companion to the RankCut AAT Recoder chapter
    demo.py              #   the L1 recoder end to end: encode -> adapt -> read, (Vt, N)
  aat-codec/             # the AAT Codec meeting the torch lanes (spec 08)
    lane_bridge.py       #   floats -> codec AATs -> Classifier adapt/read, end to end
  mlp-assimilation/      # companion to "Chapter 8: Assimilation of a MLP"
    experiment.py        #   frozen teacher -> learned interfaces -> local lane teaching
    figures.py           #   recorded article figures or a new run's results
  an-address-in-time/    # companion to "Chapter 9: An Address in Time"
    batch_and_write.py   #   magnitude carried by address timing: batch size and write strength
    sparsity.py          #   the same task as the input becomes sparse
    chain.py             #   a stage-2 bank taught from the Chapter 8 stage-1 bank's timing
    figures.py           #   the chapter's figures from the recorded or a new run
  the-assimilation-tile/ # companion to "Chapter 11: The Assimilation Generation Tile"
    smoke.py             #   convert and teach a small random matrix, no download
    run_model.py         #   layers of thirteen pretrained models on tiles (GPU for the chapter's runs)
    memristor.py         #   the symmetric pair on the MSS device, and selectorless unit crossbars
    generation.py        #   a generation bank on the MSS device
  instructions/
    compare_instructions.ipynb
  device-physics/
    iv_hysteresis.ipynb
```

New lessons get a new topic-named folder (not a number — they track topics, not publish
order, so an add-on can slot in without renumbering anything). Put shared code in `_common/`;
keep lesson-specific code in the lesson folder.

The [MLP assimilation experiment](mlp-assimilation/README.md) includes an offline
smoke run, a full Fashion-MNIST comparison, and inference checkpoints.

The [address timing experiments](an-address-in-time/README.md) run on a CPU. Two of the scripts
read the banks taught by the MLP assimilation run.

The [assimilation tile experiments](the-assimilation-tile/README.md) include an offline smoke run and
CPU runs on the memristor model. The runs on pretrained models need a GPU.

## Running

- **Notebooks** are self-contained: they `pip install ktram-neural-core` and inline their own
  helpers, so they run on Colab (badge at the top of the notebook) with nothing installed, or
  locally under `jupyter lab`. They do *not* import `_common` — that keeps Colab a one-click
  open with no repo checkout.
- **Figure scripts** import the shared helpers from `_common` and add the repo to the path
  themselves, so no install is needed. Each defaults to **its own `figures/` subdir**
  (gitignored); pass a path to write elsewhere (e.g. a website article folder):

  ```bash
  python examples/single-synapse/figures.py             # writes examples/single-synapse/figures/
  python examples/kt-bit/figures.py /path/to/article    # writes into that folder instead
  ```

## Colab

| Lesson | Notebook |
|---|---|
| The kT-bit | [Open in Colab](https://colab.research.google.com/github/knowm/ktram-neural-core/blob/main/python/examples/kt-bit/kt_bit.ipynb) |
| AHaH Attractors | [Open in Colab](https://colab.research.google.com/github/knowm/ktram-neural-core/blob/main/python/examples/ahah-attractors/ahah_attractors.ipynb) |
