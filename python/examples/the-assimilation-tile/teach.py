"""Teaching: the gated write on a stream of a bank's own inputs, against its float stand-in.

For every token the stand-in gives each lane a target level, and `lanes.adapt` writes the bank
toward it. A bank can start with several gate widths. After a short pilot the width with the lowest
bank error on the hold inputs continues and the others are dropped. The state at the end of the
stream is the state kept.
"""
import torch

import lanes
from tile import nmse


class Hold:
    """Held-out inputs of one bank as dwell codes, with the stand-in's levels and outputs."""

    def __init__(self, tb, x, dev):
        self.tb = tb
        self.d, self.s = lanes.encode(tb, x, dev)
        self.target = lanes.targets(tb, self.d)
        self.ref = tb.read(x.to(dev), chunk=512) - tb.Wmu
        self.norm = self.ref.norm(dim=-1).median().item()

    @torch.no_grad()
    def error(self, pb, noisy=False, gen=None, chunk=256):
        """Bank error of taught lanes against the stand-in, and how often their levels agree."""
        out, equal, near = [], 0, 0
        for c in range(0, len(self.d), chunk):
            level = pb.levels(self.d[c:c + chunk].transpose(0, 1), noisy, gen).transpose(0, 1)
            off = (level - self.target[c:c + chunk].long()).abs()
            equal, near = equal + (off == 0).sum().item(), near + (off <= 1).sum().item()
            out.append(lanes.decode(level, self.tb, self.s[c:c + chunk]))
        n = self.target.numel()
        return dict(bank_error=nmse(torch.cat(out), self.ref), level_agree=equal / n, level_within1=near / n)


class Teacher:
    """Teaches one bank. `tolerance` None uses `lanes.default_tolerance` of the gate width."""

    def __init__(self, tb, hold, gates, tolerance, dev, batch=4, adapt=None, log=print):
        self.tb, self.hold, self.tolerance, self.dev, self.batch, self.log = tb, hold, tolerance, dev, batch, log
        self.adapt = adapt or (lanes.adapt_sparse if torch.device(dev).type == "cuda" else lanes.adapt)
        self.arms = {g: lanes.new_banks(tb, dev) for g in gates}
        self.gate, self.tokens, self.curve = None, 0, []

    def tolerance_of(self, gate):
        return lanes.default_tolerance(gate) if self.tolerance is None else self.tolerance

    @torch.no_grad()
    def feed(self, x):
        """Teach on inputs x [N, F]. A token whose output is 50 times the median size is left out."""
        d, _ = lanes.encode(self.tb, x, self.dev)
        d = d[(self.tb.read(x, chunk=512) - self.tb.Wmu).norm(dim=-1) <= 50 * self.hold.norm]
        target = lanes.targets(self.tb, d)
        for gate, pb in self.arms.items():
            for b in range(0, len(d), self.batch):
                self.adapt(pb, d[b:b + self.batch].transpose(0, 1), target[b:b + self.batch].long().transpose(0, 1),
                           self.tolerance_of(gate), gate)
        self.tokens += len(d)

    def measure(self, gate):
        r = dict(gate=gate, tokens=self.tokens, **self.hold.error(self.arms[gate]))
        self.curve.append(r)
        self.log(f"    [{self.tb.name}] gate {gate}, {self.tokens} tokens: bank error {r['bank_error']:.4f}")
        return r["bank_error"]

    def choose(self):
        """End the pilot: keep the gate width with the lowest bank error."""
        if self.gate is None:
            self.gate = min(self.arms, key=self.measure)
            self.arms = {self.gate: self.arms[self.gate]}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @property
    def bank(self):
        return self.arms[self.gate]

    def result(self, seed=7):
        clean = self.hold.error(self.bank)
        noisy = self.hold.error(self.bank, noisy=True, gen=torch.Generator(device=self.dev).manual_seed(seed))
        return dict(gain=self.bank.gain, gate=self.gate, tolerance=self.tolerance_of(self.gate), tokens=self.tokens,
                    clean=clean, noisy=noisy, curve=self.curve)
