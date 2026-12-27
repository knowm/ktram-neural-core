"""One model, one or two layers, every weight matrix in them on tiles.

  1. collect the matrices' inputs and outputs on calibration and hold rows
  2. convert each matrix (gain sweep and refit) and score the whole model with the float stand-ins
  3. score the comparison: the same matrices rounded to 4, 6 and 8 bits
  4. teach every bank on lanes with the gated write
  5. score the whole model with the taught banks, clean and with read noise

    python run_model.py --chapter smollm2-360m           # a run of the chapter, by name (--list shows them)
    python run_model.py --model smollm2-360m --layers 16 # your own settings

A chapter run needs a CUDA GPU. Results go to figures/<name>/: run.json, the stand-ins and the
taught banks. Stand-ins are reused when the same command runs again.
"""
import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import check  # noqa: E402
import models  # noqa: E402
import modules  # noqa: E402
import teach  # noqa: E402
import tile  # noqa: E402

DEFAULTS = dict(gains=list(tile.GAINS), calib_rows=64, hold_rows=8, refit_steps=200, gates=[16, 32, 64],
                out_banks=["o_proj", "out_proj", "o", "down"], out_gates=[16], out_tolerance=4, tolerance=None,
                pilot_rows=64, teach_rows=512, epochs=1, eval_rows=64, short_windows=0, banks=None, n_val=None)


def say(s):
    print(s, flush=True)


def arguments():
    chapter = json.loads((HERE / "chapter11.json").read_text())["runs"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chapter", choices=sorted(chapter), help="use the settings of this chapter run")
    p.add_argument("--list", action="store_true", help="list the chapter runs and their settings")
    p.add_argument("--model", choices=sorted(models.MODELS))
    p.add_argument("--layers", type=int, nargs="+")
    p.add_argument("--name", help="output folder under figures/ (default: the run or model name)")
    p.add_argument("--data", type=pathlib.Path, default=HERE / "data", help="folder for tokenized text and images")
    p.add_argument("--standins-only", action="store_true", help="stop after conversion and its scores")
    p.add_argument("--no-rounding", action="store_true", help="skip the rounded comparison")
    g = p.add_argument_group("settings (override a chapter run's)")
    g.add_argument("--gains", type=float, nargs="+", help="readout gains tried in the conversion")
    g.add_argument("--calib-rows", type=int)
    g.add_argument("--hold-rows", type=int, help="at most 8 text rows or 32 images")
    g.add_argument("--refit-steps", type=int)
    g.add_argument("--gates", type=int, nargs="+", help="gate widths tried in the pilot on norm-fed banks")
    g.add_argument("--tolerance", type=int, help="tolerance of the norm-fed banks (default 2; 1 at gate width 4)")
    g.add_argument("--out-banks", nargs="+", help="names of the output banks")
    g.add_argument("--out-gates", type=int, nargs="+")
    g.add_argument("--out-tolerance", type=int)
    g.add_argument("--pilot-rows", type=int)
    g.add_argument("--teach-rows", type=int, help="text rows of 1,024 tokens, or images")
    g.add_argument("--epochs", type=int)
    g.add_argument("--eval-rows", type=int, help="measure the bank error every this many teaching rows")
    g.add_argument("--short-windows", type=int, help="also teach on every row cut into windows of this many tokens")
    g.add_argument("--banks", nargs="+", help="only these matrices of each layer")
    g.add_argument("--n-val", type=int, help="validation windows or images in the score")
    a = p.parse_args()
    if a.list:
        for name, r in chapter.items():
            print(f"{name}: {json.dumps(r['settings'])}")
        sys.exit()
    if not a.chapter and not (a.model and a.layers):
        p.error("give --chapter, or --model and --layers")
    s = dict(DEFAULTS, **(chapter[a.chapter]["settings"] if a.chapter else {}))
    s.update({k: v for k, v in vars(a).items() if v is not None and (k in DEFAULTS or k in ("model", "layers"))})
    a.name = a.name or a.chapter or a.model
    return a, s


class Run:
    def __init__(self, a, s, dev):
        self.a, self.s, self.dev, self.t0 = a, s, dev, time.time()
        self.out = HERE / "figures" / a.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.rec = dict(model=s["model"], settings=s, device=str(dev), torch=torch.__version__, scores=[], layers={})
        self.m = models.load(s["model"], dev, a.data / s["model"], s["n_val"])
        self.paths = {}                                  # "L16.k_proj" -> module path
        for layer in s["layers"]:
            for n, path in self.m.matrices(layer).items():
                if s["banks"] is None or n in s["banks"]:
                    self.paths[f"L{layer}.{n}"] = path
        if not self.paths:
            raise SystemExit("no such matrix")
        self.original = {k: modules.get_module(self.m.model, p) for k, p in self.paths.items()}
        self.m.remember()

    def layer_keys(self, layer):
        return [k for k in self.paths if k.startswith(f"L{layer}.")]

    def save(self):
        (self.out / "run.json").write_text(json.dumps(self.rec, indent=1, default=str) + "\n")

    def score(self, what, new, **info):
        """Score the whole model with `new` {key: module} in place of the original matrices."""
        for k, mod in new.items():
            modules.set_module(self.m.model, self.paths[k], mod)
        r = dict(what=what, **info, **self.m.score())
        for k in new:
            modules.set_module(self.m.model, self.paths[k], self.original[k])
        self.rec["scores"].append(r)
        self.save()
        say(f"SCORE {what}: KL {r['kl']:.5f}, top-1 {r['top1']:.4f}  ({time.time() - self.t0:.0f}s)")
        return r["kl"]

    # ----- 1. inputs and outputs -----

    @torch.no_grad()
    def collect(self, which, rows):
        """{key: inputs}, {key: outputs}, {key: mean output at position 0}, on the CPU. Matrices fed
        by the same tensor share one copy of it."""
        x, y, first, same = {}, {}, {}, {}

        def hook(k):
            def f(_, inp, out):
                t = self.m.select(inp[0]).cpu()
                if k not in same:
                    same[k] = next((j for j in x if x[j][0].shape == t.shape and torch.equal(x[j][0], t)), k)
                if same[k] == k:
                    x.setdefault(k, []).append(t)
                y.setdefault(k, []).append(self.m.select(out).cpu())
                if self.m.kind == "lm":
                    first.setdefault(k, []).append(out[:, 0].float().cpu())
            return f

        hooks = [m.register_forward_hook(hook(k)) for k, m in self.original.items()]
        for b in self.m.batches(which, rows):
            self.m.run(b)
        for h in hooks:
            h.remove()
        x = {k: torch.cat(v) for k, v in x.items()}
        return ({k: x[same[k]] for k in self.paths}, {k: torch.cat(v) for k, v in y.items()},
                {k: torch.cat(v).mean(0) for k, v in first.items()})

    # ----- 2 and 3. conversion -----

    def convert(self):
        s, dev = self.s, self.dev
        x, y, self.first = self.collect("calib", s["calib_rows"])
        self.hold_x, hold_y, _ = self.collect("hold", s["hold_rows"])
        path = self.out / "standins.pt"
        config = {k: s[k] for k in ("model", "gains", "calib_rows", "hold_rows", "refit_steps")}
        kept = torch.load(path) if path.exists() else {}
        kept = kept if kept.get("config") == config else dict(config=config, banks={})
        self.standins = {}
        for k, m in self.original.items():
            if k not in kept["banks"]:
                size = y[k].norm(dim=-1)
                keep = size <= 50 * size.median()            # a few tokens with huge outputs would own the fit
                tb, sweep = tile.convert(k, m.weight.detach().float(), x[k][keep].to(dev), y[k][keep].to(dev),
                                         self.hold_x[k].to(dev), hold_y[k].to(dev), m.bias, s["gains"], s["refit_steps"], say)
                kept["banks"][k] = dict(state=tb.state(), record=dict(gain=tb.gain, sweep=sweep, **tile.counts(tb)))
                torch.save(kept, path)
            self.standins[k] = tile.TileBank.load(kept["banks"][k]["state"], dev)
            layer, n = k[1:].split(".", 1)
            self.rec["layers"].setdefault(layer, {})[n] = dict(convert=kept["banks"][k]["record"])

    def standin(self, k, first):
        return modules.StandinLinear(self.standins[k], self.first.get(k) if first else None)

    def score_standins(self):
        """Score the stand-ins. For a language model, position 0 can use a stored constant (each matrix's
        mean output there) in place of the read. Each layer keeps whichever choice scores the lower KL."""
        layers = self.s["layers"]
        self.use_first = {}
        for layer in layers:
            kl = {}
            for first in (False, True) if self.m.kind == "lm" else (False,):
                tag = ", position 0 stored" if first else ""
                kl[first] = self.score(f"layer {layer}, float stand-in{tag}", {k: self.standin(k, first) for k in self.layer_keys(layer)},
                                       read="stand-in", layers=[layer], position0_stored=first)
            self.use_first[layer] = min(kl, key=kl.get)
        self.rec["position0_stored"] = self.use_first
        self.score(f"layers {layers}, float stand-in", {k: self.standin(k, self.stored(k)) for k in self.paths},
                   read="stand-in", layers=layers, position0_stored=self.use_first)
        for bits in () if self.a.no_rounding else (4, 6, 8):
            self.score(f"layers {layers}, rounded to {bits} bits", {k: modules.RoundedLinear(m, bits) for k, m in self.original.items()},
                       read="rounded", layers=layers, bits=bits)

    def stored(self, k):
        return self.use_first[int(k[1:].split(".", 1)[0])]

    # ----- 4. teaching -----

    def stream(self, windows, select):
        """One forward pass of the original model; {key: its input rows}."""
        x = {}
        hooks = [m.register_forward_pre_hook(lambda _, inp, k=k: x.__setitem__(k, select(inp[0]))) for k, m in self.original.items()]
        self.m.run(windows)
        for h in hooks:
            h.remove()
        return x

    def teach(self):
        s = self.s
        teachers = {}
        for k, tb in self.standins.items():
            out = k.split(".", 1)[1] in s["out_banks"]
            teachers[k] = teach.Teacher(tb, teach.Hold(tb, self.hold_x[k], self.dev), s["out_gates"] if out else s["gates"],
                                        s["out_tolerance"] if out else s["tolerance"], self.dev, log=say)
        rows = 0
        for epoch in range(s["epochs"]):
            for b in self.m.batches("teach", s["teach_rows"]):
                passes = [self.stream(b, lambda x: self.m.select(x, teach=True))]
                if s["short_windows"] and self.m.kind == "lm":
                    passes.append(self.stream(b.reshape(-1, s["short_windows"]), lambda x: x.reshape(-1, x.shape[-1]).float()))
                for x in passes:
                    for k, t in teachers.items():
                        t.feed(x[k])
                rows += len(b)
                if rows >= s["pilot_rows"]:
                    for t in teachers.values():
                        t.choose()
                    if rows % s["eval_rows"] == 0:
                        say(f"  {rows} rows ({time.time() - self.t0:.0f}s)")
                        for t in teachers.values():
                            t.measure(t.gate)
        self.banks = {}
        for k, t in teachers.items():
            t.choose()
            self.banks[k] = t.bank
            layer, n = k[1:].split(".", 1)
            r = self.rec["layers"][layer][n]["lanes"] = t.result()
            say(f"BANK {k}: gain {r['gain']:g}, gate {r['gate']}, tolerance {r['tolerance']}, {r['tokens']} tokens, "
                f"bank error {r['clean']['bank_error']:.5f} clean, {r['noisy']['bank_error']:.5f} with read noise")
        torch.save({k: pb.state() for k, pb in self.banks.items()}, self.out / "banks.pt")
        self.save()

    # ----- 5. the model on lanes -----

    def score_lanes(self, seed=1234):
        layers = self.s["layers"]
        mods = {k: modules.LanesLinear(self.standins[k], self.banks[k], self.first.get(k) if self.stored(k) else None)
                for k in self.paths}
        for noisy in (False, True):
            gen = torch.Generator(device=self.dev).manual_seed(seed)
            for m in mods.values():
                m.noisy, m.gen = noisy, gen
            self.score(f"layers {layers} on lanes, {'with read noise' if noisy else 'clean'}", mods,
                       read="lanes noisy" if noisy else "lanes clean", layers=layers)
        if len(layers) > 1:
            for m in mods.values():
                m.noisy = False
            for layer in layers:
                self.score(f"layer {layer} on lanes, clean", {k: mods[k] for k in self.layer_keys(layer)}, read="lanes clean", layers=[layer])


@torch.no_grad()
def main():
    a, s = arguments()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    check.lanes_match_library(dev, steps=50)             # stop before a long run if this machine rounds differently
    run = Run(a, s, dev)
    say(f"{a.name} on {dev}: {', '.join(run.paths)}")
    run.convert()
    run.score_standins()
    if not a.standins_only:
        run.teach()
        run.score_lanes()
    say(f"done ({time.time() - run.t0:.0f}s): {run.out / 'run.json'}")


if __name__ == "__main__":
    main()
