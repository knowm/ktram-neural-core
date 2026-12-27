"""A generation bank on the memristor model: 16 WTA Groups of 16 lanes that fill in masked symbols.

The bank reads a tuple of 16 symbols, each from an alphabet of 16, with a random part of them masked.
Every WTA Group picks one symbol. The symbols are the 16-book image codes of CHILL ZEN, so this
script needs that repository's code file (see the README):

    python generation.py --codes PATH/TO/CHILL-ZEN/artifacts/backbone-codes.pt

symmetric  the symmetric pair, decided on the FFLV read. In each WTA Group the target lane is low when
           it does not lead every other lane by the margin, and another lane is high when it comes
           within the margin of the target. A low lane gets FH then RH, a high lane FL then RL.
           Runs on the MSS device.
chillzen   CHILL ZEN's own rule on the byte device: FF, then RH on the target lane, RL on another lane
           that fired, RF on the rest. The batch's steps are summed before the clamp.

The label address of CHILL ZEN's banks is left out here. The score is the share of masked symbols of
2,000 held-out images that the bank fills in correctly.
"""
import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from memristor import MSS, RAIL, mss_drive, round_half_up  # noqa: E402

BOOKS = GROUPS = 16
SYMBOLS = 16
LANES = GROUPS * SYMBOLS
MARGIN = 0.1


def one_hot(a):
    """Symbols [B, 16], -1 = masked -> active lines [B, 256]."""
    lines = torch.zeros(len(a), BOOKS * SYMBOLS, dtype=torch.float64)
    return lines.scatter_(1, torch.arange(BOOKS) * SYMBOLS + a.clamp(min=0), (a >= 0).double())


class Bank:
    """A synapse pair per lane, book and symbol, read by the divider read (sum of Ga - Gb over their total)."""

    def __init__(self, seed):
        self.gen = torch.Generator().manual_seed(100 + seed)
        self.x = [(0.05 * torch.randn(LANES, BOOKS, SYMBOLS, generator=self.gen, dtype=torch.float64)).clamp(0, 1) for _ in "ab"]
        self.pulses = self.tokens = 0

    def y(self, active):
        a, b = (g.reshape(LANES, -1) for g in self.conductance())
        top, total = active @ (a - b).T, active @ (a + b).T
        return torch.where(total != 0, top / torch.where(total != 0, total, 1.0), 0.0)


class MemristorBank(Bank):
    """The symmetric pair on the MSS device."""

    def conductance(self):
        floor = 1 / (MSS.Roff / MSS.Ron - 1)                       # lowest conductance over the conductance range
        return [x + floor for x in self.x]

    def write(self, va, vb, a):
        """One pulse per token in turn, on every line that is on. va, vb [B, lanes]: volts on each side."""
        for t in range(len(a)):
            books = (a[t] >= 0).nonzero()[:, 0]
            if not len(books) or not (va[t].any() or vb[t].any()):
                continue
            for x, v in zip(self.x, (va[t], vb[t])):
                at = x[:, books, a[t, books]]
                volts = v[:, None].expand(-1, len(books))
                z = torch.randn(2, *at.shape, generator=self.gen, dtype=torch.float64)
                x[:, books, a[t, books]] = torch.where(volts != 0, mss_drive(at, volts, z[0], z[1]), at)

    def adapt(self, a, goal):
        active = one_hot(a)
        y = self.y(active).view(-1, GROUPS, SYMBOLS)
        target = torch.zeros_like(y, dtype=torch.bool).scatter_(-1, goal[..., None], True)
        lead = (y * target).sum(-1, keepdim=True)
        rival = y.masked_fill(target, -2.0).amax(-1, keepdim=True)
        on = active.any(1, keepdim=True)
        low = ((target & (lead < rival + MARGIN)).view(-1, LANES) & on).double()
        high = ((~target & (y > lead - MARGIN)).view(-1, LANES) & on).double()
        write = 2 * RAIL
        self.write(write * low, write * high, a)                   # FH on low lanes, FL on high lanes
        self.write(-write * high, -write * low, a)                 # RL on high lanes, RH on low lanes
        self.pulses += 2 * int((low + high).sum())
        self.tokens += len(a)


class ByteBank(Bank):
    """CHILL ZEN's rule on the byte device."""

    def __init__(self, seed):
        super().__init__(seed)
        self.x = [1 + torch.trunc(254 * x) for x in self.x]

    def conductance(self):
        return self.x

    def write(self, va, vb, active):
        self.x = [(x + (round_half_up(v).T @ active).view_as(x)).clamp(1, 255) for x, v in zip(self.x, (va, vb))]

    def adapt(self, a, goal):
        active = one_hot(a)
        on = active.any(1, keepdim=True).double()                  # a fully masked token writes nothing
        y = self.y(active)
        self.write((1 - y) * on, (1 + y) * on, active)             # FF
        target = torch.zeros(len(a), GROUPS, SYMBOLS, dtype=torch.bool).scatter_(-1, goal[..., None], True).view(-1, LANES)
        node = torch.where(target, -1.0, torch.where(y > 0, 1.0, -self.y(active)))
        self.write((-1 - node) * on, (-1 + node) * on, active)     # RH, RL or RF
        self.pulses += 2 * active.shape[0] * LANES
        self.tokens += len(a)


class Task:
    def __init__(self, path, seed):
        codes = torch.load(path, map_location="cpu")["16x16@p0.5"]
        self.train, self.test = codes["tr"].long(), codes["ev"].long()
        self.shown, self.masked = self.mask(self.test, torch.Generator().manual_seed(9))
        self.gen = torch.Generator().manual_seed(300 + seed)
        self.order, self.at = torch.randperm(len(self.train), generator=self.gen), 0
        common = torch.stack([torch.bincount(c, minlength=SYMBOLS).argmax() for c in self.train.T])
        self.prior = (common == self.test)[self.masked].double().mean().item()

    @staticmethod
    def mask(codes, gen):
        """Each image keeps each symbol with its own random probability."""
        keep = torch.rand(len(codes), generator=gen)
        masked = torch.rand(len(codes), BOOKS, generator=gen) >= keep[:, None]
        return codes.masked_fill(masked, -1), masked

    def batch(self, n):
        if self.at + n > len(self.order):
            self.order, self.at = torch.randperm(len(self.train), generator=self.gen), 0
        goal = self.train[self.order[self.at:self.at + n]]
        self.at += n
        return self.mask(goal, self.gen)[0], goal

    def filled(self, bank):
        pick = bank.y(one_hot(self.shown)).view(-1, GROUPS, SYMBOLS).argmax(-1)
        return (pick == self.test)[self.masked].double().mean().item()


@torch.no_grad()
def teach(path, rule, tokens=20480, batch=16, seed=0):
    t0 = time.time()
    bank, task = (MemristorBank if rule == "symmetric" else ByteBank)(seed), Task(path, seed)
    for _ in range(tokens // batch):
        bank.adapt(*task.batch(batch))
    return dict(rule=rule, device="mss" if rule == "symmetric" else "byte", tokens=tokens, batch=batch, seed=seed, filled=task.filled(bank),
                most_common_symbol=task.prior, pulses_per_lane_per_token=bank.pulses / (bank.tokens * LANES), seconds=round(time.time() - t0, 1)), bank


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--codes", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(2)
    runs = []
    for rule, batch in (("symmetric", 16), ("chillzen", 16), ("chillzen", 256)):
        r, _ = teach(a.codes, rule, batch=batch, seed=a.seed)
        runs.append(r)
        print(f"{rule} on {r['device']}, batch {batch}: {r['filled']:.4f} of masked symbols filled correctly "
              f"(most common symbol {r['most_common_symbol']:.4f}), {r['seconds']:.0f}s", flush=True)
    out = HERE / "figures" / f"generation-seed{a.seed}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(runs, indent=1) + "\n")


if __name__ == "__main__":
    main()
