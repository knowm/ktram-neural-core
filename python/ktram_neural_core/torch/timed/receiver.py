"""The receiver: a Classifier whose lanes integrate dwell-coded lines (charge-sum back end).

Inherits `Classifier`: `read`, `read_sampled` and `adapt` are its own, unchanged. Adds:

  read_dwell_y(dwell, ...)     the integrated node value per lane, in units of V (design/debug)
  read_dwell(dwell, ...)       rank cut of that value (the one inference read on dwell input)
  read_dwell_sampled(...)      the same with the bank's noise law and the comparator
  adapt_dwell(dwell, target)   FF read on dwell input, then RH / RL / RF on every synapse of an
                               active line, with or without the update scaled by dwell / T

Data model: a dwell entry names a unit crossbar, and the index within it is the layer. The dwell
tensor [..., K, S] is K units; the S axis is the layer index, and a read uses one layer, so at
most one entry per unit is nonzero in a legal input. "Line" below = one unit crossbar at the
layer index.

The node model. A line i on for dwell_i clocks at the read voltage V, through synapse
(Ga, Gb) into a node held near zero, deposits charge proportional to (Ga - Gb) * dwell_i.
The node value in units of V is

    y_node = gain * sum_i (Ga_i - Gb_i) * f(dwell_i) / (GMAX * T * K)

with K the number of spaces (sender groups), so |y_node| <= gain at the full swing of one
maximal line per space; it saturates at the rails (+-1). `gain` stands for V*dt/C and is the
one design knob. f(d) = d with no leakage; with leakage lam per clock
f(d) = (1 - (1 - lam)^d) / lam, and the held value decays by (1 - lam)^hold over the
receiver's own sweep. `lane_gain` [L] (or [G, L]) injects per-lane capacitor spread; it applies
to the reads only, `adapt_dwell` does not take it. CPU tensors only.
"""
import torch

from .. import _lane
from .._lane import GMAX, GMIN, check_feedback, java_round, rank_cut
from ..classifier import Classifier


class DwellClassifier(Classifier):
    """A `Classifier` that also reads and learns from dwell-coded input. K is the sender's lane
    count and S the number of layers the unit crossbars hold; same weights, same constructor."""

    # ----- weights as (diff, mag) floats, both tiers -----

    def _diff_mag(self):
        if self.frozen:
            return (self.qdiff.double() * self.diff_scale, self.qmag.double() * self.mag_scale)
        ga, gb = self.ga.double(), self.gb.double()
        return ga - gb, ga + gb

    @staticmethod
    def _f(dwell, leak):
        d = dwell.double()
        if leak <= 0.0:
            return d
        return (1.0 - (1.0 - leak) ** d) / leak

    def read_dwell_y(self, dwell, T, gain=1.0, lane_gain=None, leak=0.0, hold=0, clock=1.0):
        """(y_node, m) per lane: [..., L] or [..., G, L]. dwell: [..., K, S] clocks per line
        (0 = never on); `clock` scales every dwell (a clock-rate change: half the clock, half
        the charge)."""
        diff, mag = self._diff_mag()                                   # [L,K,S] / [G,L,K,S]
        K = self.num_spaces
        f = self._f(dwell * clock, leak) * (1.0 - leak) ** hold         # [..., K, S]
        lead = f.shape[:-2]
        fl = f.reshape(-1, K * self.num_channels)                       # [B, KS]
        if self.num_groups is None:
            top = fl @ diff.reshape(self.num_lanes, -1).T               # [B, L]
            m = fl @ mag.reshape(self.num_lanes, -1).T
        else:
            top = fl @ diff.reshape(self.num_groups * self.num_lanes, -1).T
            m = fl @ mag.reshape(self.num_groups * self.num_lanes, -1).T
            top = top.reshape(-1, self.num_groups, self.num_lanes)
            m = m.reshape(-1, self.num_groups, self.num_lanes)
        y = gain * top / (GMAX * T * K)                                # clock scales the charge
        if lane_gain is not None:
            y = y * lane_gain.double()
        y = y.clamp(-1.0, 1.0)
        m = m / T                                                       # dwell-weighted active magnitude
        shape = (*lead, self.num_lanes) if self.num_groups is None else (*lead, self.num_groups, self.num_lanes)
        return y.reshape(shape), m.reshape(shape)

    def read_dwell(self, dwell, T, **kw):
        """Rank cut of the integrated node values: the receiver's one read at frame end."""
        y, _ = self.read_dwell_y(dwell, T, **kw)
        return rank_cut(y, self.Vt, self.N)

    def read_dwell_sampled(self, dwell, T, T_dev, generator=None, **kw):
        """`read_dwell` with the bank's read noise and comparator noise on the node value;
        `T_dev` is the device noise gain, as in `Classifier.read_sampled`."""
        y, m = self.read_dwell_y(dwell, T, **kw)
        return rank_cut(_lane.sample_read(y, m, T_dev, self.noise, generator), self.Vt, self.N)

    # ----- learning on dwell input -----

    def adapt_dwell(self, dwell, target, T, feedback="hard", scale_updates=False, gain=1.0,
                    write="frame", tick=1):
        """One supervised step on dwell-coded input. The FF read is the integrating read; the
        per-lane instruction is that of `Classifier.adapt` (target -> RH, fired -> RL, else RF
        with a fresh re-read); it lands on every synapse whose line was on. With `scale_updates` the delta
        is multiplied by dwell / T (a line on for a fraction of the frame gets that fraction
        of the write), rounded half-up as the byte model rounds. Batch = one step: deltas
        accumulate, then one clamp, as in `Classifier.adapt`. On dense input that skips the
        saturation a device reaches frame by frame, so teach at a batch of 16 or fewer.

        `write="dwell"` is the dwell-proportional write the chapter tests and rejects: the frame
        is replayed after the read at the write voltage, each unit held for its dwell, the
        per-lane direction latched from the read. The byte device ignores pulse width, so a unit held for d clocks receives
        ceil(d / tick) unit pulses: `tick` is the replay tick in clocks (1 = one pulse per
        clock, up to T per frame; 4 = the 4-bit record grid, up to T/4). Exact integers, no
        rounding. `write="frame"`, the default, is one pulse per on line, dwell ignored."""
        feedback = check_feedback(feedback)
        if self.frozen:
            raise RuntimeError("frozen pack weights cannot adapt")
        self._bag = {}
        K, S, L, G = self.num_spaces, self.num_channels, self.num_lanes, self.num_groups
        gshape = () if G is None else (G,)
        d = dwell.reshape(-1, K, S)
        B = d.shape[0]
        tgt = target.reshape(B, *gshape, -1).to(torch.int64)
        active = d > 0
        if write not in ("frame", "dwell"):
            raise ValueError(f"write must be 'frame' or 'dwell', got {write!r}")
        if write == "dwell":
            if scale_updates:
                raise ValueError("scale_updates is the fractional write; it is not combined with write='dwell'")
            w = torch.ceil(d.double() / tick) * active.double()             # pulses per unit [B, K, S]
        else:
            w = (d.double() / T) if scale_updates else active.double()      # [B, K, S]

        def apply(dga, dgb):
            # dga/dgb: [B, *gshape, L] int32 per-lane deltas -> every active synapse.
            # Unscaled: the per-synapse delta is the lane's integer delta on every active line,
            # so the batch sum is an exact einsum. Scaled: each synapse's fractional pulse is
            # rounded half-up on its own, so it is materialized in chunks.
            if not scale_updates:
                eq = "bl,bks->lks" if G is None else "bgl,bks->glks"
                va = torch.einsum(eq, dga.double(), w).to(self.ga.dtype)
                vb = torch.einsum(eq, dgb.double(), w).to(self.gb.dtype)
            else:
                va = torch.zeros_like(self.ga)
                vb = torch.zeros_like(self.gb)
                for c in range(0, B, 16):
                    wc = w[c:c + 16].reshape(-1, *([1] * len(gshape)), 1, K, S)
                    ac = dga[c:c + 16].double().unsqueeze(-1).unsqueeze(-1) * wc
                    bc = dgb[c:c + 16].double().unsqueeze(-1).unsqueeze(-1) * wc
                    va += java_round(ac).sum(0).to(self.ga.dtype)
                    vb += java_round(bc).sum(0).to(self.gb.dtype)
            self.ga.add_(va).clamp_(GMIN, GMAX)
            self.gb.add_(vb).clamp_(GMIN, GMAX)

        y, _ = self.read_dwell_y(d, T, gain=gain)
        vy = self.vf * y
        apply(java_round(self.vf - vy).to(torch.int32), java_round(vy + self.vf).to(torch.int32))

        tmask = torch.zeros(B, *gshape, L + 1, dtype=torch.bool)
        tmask.scatter_(-1, torch.where(tgt >= 0, tgt, torch.full_like(tgt, L)), True)
        tmask = tmask[..., :L]
        fired = y > 0
        is_rl = (fired & ~tmask) if feedback == "hard" else torch.zeros_like(tmask)

        y2, _ = self.read_dwell_y(d, T, gain=gain)
        vy_rf = self.vr * y2
        dga_rf = java_round(self.vr - vy_rf).to(torch.int32)
        dgb_rf = java_round(vy_rf + self.vr).to(torch.int32)
        vy_rh = 1.0 * self.vr
        dga_rh = int(java_round(torch.tensor(self.vr - vy_rh)).item())
        dgb_rh = int(java_round(torch.tensor(vy_rh + self.vr)).item())
        vy_rl = -1.0 * self.vr
        dga_rl = int(java_round(torch.tensor(self.vr - vy_rl)).item())
        dgb_rl = int(java_round(torch.tensor(vy_rl + self.vr)).item())
        dga_fb = torch.where(tmask, dga_rh, torch.where(is_rl, dga_rl, dga_rf))
        dgb_fb = torch.where(tmask, dgb_rh, torch.where(is_rl, dgb_rl, dgb_rf))
        apply(dga_fb, dgb_fb)
        return rank_cut(y, self.Vt, self.N)

    # ----- helpers -----

    @classmethod
    def from_pack_grouped(cls, path, G, L, noise=None, Vt=0.0, N=None):
        """A flat pack as G groups of L lanes (flat lane g*L+l -> group g, lane l): a view."""
        b = cls.from_pack(path)
        g = cls(L, b.num_spaces, b.num_channels, num_groups=G, Vt=Vt, N=N,
                init="low_noiseless", noise=noise if noise is not None else b.noise)
        g.frozen = True
        delattr(g, "ga")
        delattr(g, "gb")
        g.register_buffer("qdiff", b.qdiff.reshape(G, L, b.num_spaces, b.num_channels).clone())
        g.register_buffer("qmag", b.qmag.reshape(G, L, b.num_spaces, b.num_channels).clone())
        g.diff_scale, g.mag_scale = b.diff_scale, b.mag_scale
        return g
