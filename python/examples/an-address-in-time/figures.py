"""Draw the chapter's figures from saved results; nothing is recomputed.

Reads figures/<script>.json where you have run a script, else reference-run.json.
"""

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlelocation": "left", "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7})
STYLE = {"full": (BLUE, "o", "full-resolution timing"), "16 levels": (ORANGE, "s", "16 levels"),
         "order only": (AQUA, "^", "address order only"), "set only": (YELLOW, "D", "active identities only")}


def load(name):
    path = HERE / "figures" / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    return json.loads((HERE / "reference-run.json").read_text())[name]


def save(fig, out, name, ax, ncol):
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=ncol)
    fig.savefig(out / name, dpi=160, facecolor="white")
    plt.close(fig)


def timing_code(out):
    """Figure 1: a schematic of one frame."""
    steps, outputs = 64, (0.9, 0.55, 0.3, 0.1)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, layout="constrained")
    top.plot([0, steps], [1, 0], color=MUTED)
    for i, y in enumerate(outputs):
        trip = steps - int(y * steps) + 1
        top.hlines(y, 0, trip, color=BLUE, lw=1, ls=":")
        top.plot(trip, y, "o", color=BLUE)
        bottom.barh(-i, steps - trip + 1, left=trip - 1, height=0.5, color=BLUE)
        bottom.text(steps + 1, -i, f"dwell {steps - trip + 1}", va="center", color=MUTED)
    top.set(ylabel="Sender lane output", title="Trip step and dwell over one frame")
    bottom.set(xlabel="Ramp step", ylabel="Receiver unit on", xlim=(0, steps + 12), yticks=[0, -1, -2, -3],
               yticklabels=["lane 1", "lane 2", "lane 3", "lane 4"])
    bottom.grid(False)
    fig.savefig(out / "fig1-on-time-code.png", dpi=160, facecolor="white")
    plt.close(fig)


def resolution(out):
    r = load("timing_resolution")["levels"]
    fig, (alone, ax) = plt.subplots(1, 2, figsize=(7, 4.4), sharey=True, layout="constrained",
                                    width_ratios=(1, 7))
    sources = (("real", "Chapter 8 bank (sparse)"), ("gaussian", "Gaussian (dense)"),
               ("laplace", "Laplace (dense)"), ("lone_strong", "one strong lane per group"))
    for (source, label), (color, marker, _) in zip(sources, STYLE.values()):
        rows = r[source]["rows"]
        ax.plot([x["levels"] for x in rows], [x["agreement"] for x in rows], color=color, marker=marker, label=label)
        alone.plot(0, r[source]["order_only"]["agreement"], color=color, marker=marker)
    ax.axvline(16, color=MUTED, lw=1, ls="--", label="16 levels, 4 bits")
    ax.set_xscale("log", base=2)
    levels = [x["levels"] for x in r["real"]["rows"]]
    ax.set_xticks(levels, [str(x) for x in levels])
    ax.set(xlabel="Timing levels per frame", title="Winner agreement vs timing levels", ylim=(0, 1.03))
    alone.set(ylabel="Winner agreement with the floating-point sum", xlim=(-0.6, 0.6))
    alone.set_xticks([0], ["order\nonly"])
    save(fig, out, "fig2-resolution-knob.png", ax, 2)


def swing(out):
    r = load("gain_sweep")
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for code in ("full", "16 levels", "order only"):
        color, marker, label = STYLE[code]
        rows = sorted((x for x in r["rows"] if x["code"] == code and x["condition"].startswith("gain")),
                      key=lambda x: float(x["condition"].split()[1]))
        ax.plot([x["swing_p99"] for x in rows], [x["noisy"] for x in rows], color=color, marker=marker, label=label)
    ax.axhline(r["float_under_comparator"], color=MUTED, lw=1, ls="--", label="floating-point target, same comparator")
    ax.set(xlabel="99th-percentile output swing, fraction of the rail", ylabel="Winner agreement under read noise",
           title="Winner agreement vs output swing", ylim=(0.86, 1.005))
    save(fig, out, "fig3-swing-vs-noise.png", ax, 2)


def batch_and_write(out):
    rows = load("batch_and_write")["write"]
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for pulses, (color, marker, _) in zip((1, 2, 4, 8), STYLE.values()):
        r = sorted((x for x in rows if x["pulses"] == pulses), key=lambda x: x["batch"])
        ax.plot([x["batch"] for x in r], [x["test"] for x in r], color=color, marker=marker,
                label="one pulse per active line" if pulses == 1 else f"dwell-proportional, up to {pulses} pulses")
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 64, 256], ["16", "64", "256"])
    ax.set(xlabel="Batch size", ylabel="Test agreement", title="Test agreement vs batch size", ylim=(0, 0.8))
    save(fig, out, "fig4-batch-and-write.png", ax, 2)


def sparsity(out):
    r = load("sparsity")
    active = sorted((int(k) for k in r), reverse=True)
    fig, axes = plt.subplots(2, 1, figsize=(7, 7.4), sharex=True, layout="constrained")
    for ax, key, title in zip(axes, ("test", "test_noisy"), ("without read noise", "with read noise")):
        for code, (color, marker, label) in STYLE.items():
            y = [next(x[key] for x in r[str(k)]["lanes"] if x["code"] == code and x["batch"] == 16) for k in active]
            ax.plot(active, y, color=color, marker=marker, label=label, ls="--" if code == "16 levels" else "-")
        for ref, ls, label in (("float_linear", "-", "float: linear layer"),
                               ("perceptron_update_sign_x", "--", "float: perceptron, sign-only update")):
            ax.plot(active, [r[str(k)][ref]["test"] for k in active], color=MUTED, lw=1.2, ls=ls, label=label)
        ax.set(ylabel="Test agreement", title=f"Test agreement vs active inputs, {title}", ylim=(0, 1))
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(active, [str(k) for k in active])
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Active input dimensions per frame, of 64")
    save(fig, out, "fig5-sparsity.png", axes[0], 2)


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for draw in (timing_code, resolution, swing, batch_and_write, sparsity):
        draw(out)
    print(f"Figures written to {out}")
