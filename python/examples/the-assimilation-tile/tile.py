"""The assimilation tile's format, and the conversion of one weight matrix into it (float stand-in).

One tile is 256 lines by 256 lanes. It holds a 128 by 128 block of signed weights at 4 synapses per
weight: each input coefficient has a line for its positive part and a line for its negative part,
and each output has a lane for its positive part and a lane for its negative part. The input code
has 128 dwell ticks, the readout ramp has 128 steps, and a conductance is a byte in 1..255.

A matrix W [D, F] becomes ceil(F / 128) input slices by ceil(D / 128) output groups. Lanes are
independent, so the output grouping changes no arithmetic, and the code keeps all D outputs of a
slice together. Edge tiles are padded with zero columns.

Conversion uses calibration inputs and no training:

  1. subtract the mean input (its output, W mu, is added back digitally)
  2. divide each input by a smoothing divisor and fold the divisor into the weights
  3. rotate each slice by a random-sign Hadamard matrix and fold the rotation into the weights
  4. zoom: divide each slice of each token by its largest scaled coefficient
  5. code each coefficient as 0..128 dwell ticks
  6. read each lane at a fixed scale per slice and output, decode, multiply by the zoom, add the slices
  7. refit the weights by least squares inside the range one lane can hold at the gain

`TileBank` runs steps 1 to 6 in floating point. That is the chapter's "float stand-in". Everything
outside the weights is digital work around the tile. No lanes are read or written in this file.
"""
import copy
import time

import torch
import torch.nn.functional as F

SLICE = 128                  # input coefficients per tile
LINES = LANES = 2 * SLICE    # 256 lines, 256 lanes (128 signed outputs)
T = 128                      # dwell ticks of the input code
STEPS = 128                  # steps of the readout ramp
GAINS = (16.0, 32.0, 64.0, 128.0)
GMAX, DMAX = 255, 254        # largest conductance; largest difference Ga - Gb


def padded(f):
    return -(-f // SLICE) * SLICE


def tiles_of(d, f):
    return padded(f) // SLICE * -(-d // SLICE)


def pad_in(x, width):
    return x if x.shape[-1] == width else F.pad(x, (0, width - x.shape[-1]))


def nmse(a, y):
    """Bank error: squared error over the reference's squared norm."""
    return ((a - y) ** 2).sum().item() / (y ** 2).sum().item()


def hadamard(w, seed=0):
    """Orthogonal Hadamard matrix [w, w] with random row signs."""
    h = torch.ones(1, 1)
    while h.shape[0] < w:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    g = torch.Generator().manual_seed(seed)
    sign = (torch.randint(0, 2, (w,), generator=g) * 2 - 1).float()
    return sign[:, None] * (h / w ** 0.5)


def quantile(y, q, width=256):
    """Per-column quantile in column chunks (torch.quantile limits its input size); None = the maximum."""
    if q is None:
        return y.amax(0)
    return torch.cat([y[:, i:i + width].quantile(q, dim=0) for i in range(0, y.shape[1], width)])


def readout(f, fs):
    """The ramp readout of a signed output: its level, decoded at the middle of the level."""
    return torch.sign(f) * ((torch.floor(f.abs() / fs * STEPS) + 1).clamp(max=STEPS) - 0.5) / STEPS * fs


class TileBank:
    """One converted matrix: M slices of w = 128 coefficients (2w lines each), D signed outputs.

    W0 [M, 2w, D] is the weight before the range limit and W the weight in use, limited to what a
    lane can hold and rounded to the byte grid. fs [M, D] is the readout scale, sc [M w] the scale
    of each coefficient."""

    KEYS = ("name", "M", "w", "gain", "F_real", "sc", "W0", "fs", "Q", "mu", "Wmu", "din", "bias")

    def __init__(self, name, M, w, gain, F_real, sc, W0, fs, Q, mu=None, Wmu=None, din=None, bias=None):
        self.name, self.M, self.w, self.gain, self.F_real = name, M, w, gain, F_real
        self.sc, self.W0, self.fs, self.Q, self.mu, self.Wmu, self.din, self.bias = sc, W0, fs, Q, mu, Wmu, din, bias

    def limits(self):
        """[M, D]: the largest weight a lane can hold at the gain. The last slice has one line more,
        the always-on line."""
        lines = torch.full((self.M, 1), 2.0 * self.w, device=self.fs.device)
        lines[-1] += 1
        return self.gain / lines * self.fs

    def fit_to_lanes(self):
        """Apply the range limit and the byte grid to W0."""
        lim = self.limits()[:, None]
        step = lim / GMAX
        w = torch.maximum(torch.minimum(self.W0, lim), -lim)
        self.W = (w / step).round().clamp(-DMAX, DMAX) * step
        return self

    def clipped(self):
        """Share of weights over the range limit, and the share of squared weight the limit removes."""
        lim = self.limits()[:, None]
        cut = (self.W0.abs() - lim).clamp(min=0)
        return (self.W0.abs() > lim).float().mean().item(), (cut ** 2).sum().item() / (self.W0 ** 2).sum().item()

    # ----- the digital encoder -----

    def pre(self, h):
        if self.mu is not None:
            h = h - self.mu
        if self.din is not None:
            h = h / self.din
        return h

    def rotate(self, h):
        return (h.reshape(*h.shape[:-1], self.M, self.w) @ self.Q).reshape(h.shape)

    def zoomed(self, h):
        """(rotated coefficients over the zoom [N, M, w], zoom [N, M])."""
        z = self.rotate(h).reshape(-1, self.M, self.w)
        s = (z.abs() / self.sc.view(self.M, self.w)).amax(-1).clamp(min=1e-6)
        return z / s[..., None], s

    def _lines(self, c, zs):
        return torch.stack([c * (zs > 0), c * (zs < 0)], -1).flatten(-2)

    def units(self, zs):
        """Dwell of every line as a fraction of T [N, M, 2w], on the T-tick grid."""
        c = torch.floor(zs.abs() / self.sc.view(self.M, self.w) * T + 0.5).clamp(0, T) / T
        return self._lines(c, zs)

    def units_exact(self, zs):
        return self._lines((zs.abs() / self.sc.view(self.M, self.w)).clamp(max=1.0), zs)

    # ----- the stand-in read -----

    def slice_out(self, u):
        """Each slice's signed outputs before the readout [N, M, D]."""
        return torch.einsum("tmk,mkd->tmd", u, self.W)

    @torch.no_grad()
    def read(self, x, chunk=4096):
        """The matrix product W x without the bias, x [N, F]."""
        x = pad_in(x, self.M * self.w)
        out = []
        for c in range(0, x.shape[0], chunk):
            zs, s = self.zoomed(self.pre(x[c:c + chunk]))
            y = readout(self.slice_out(self.units(zs)), self.fs)
            y = (y * s[..., None]).sum(1)
            out.append(y + self.Wmu if self.Wmu is not None else y)
        return torch.cat(out)

    # ----- saving -----

    def state(self):
        return {k: v.cpu() if torch.is_tensor(v) else v for k, v in ((k, getattr(self, k)) for k in self.KEYS)}

    @classmethod
    def load(cls, state, dev):
        return cls(**{k: v.to(dev) if torch.is_tensor(v) else v for k, v in state.items()}).fit_to_lanes()


@torch.no_grad()
def build(name, weight, x, gain, alpha=0.5, in_q=0.999, n_scale=32768):
    """Steps 1 to 5 for a weight [D, F] on calibration inputs x [N, F], plus the readout scales."""
    D, f = weight.shape
    width = padded(f)
    weight = weight.float()
    mu = x.mean(0)
    wmu = mu @ weight.T
    xs = x - mu
    ax, aw = xs.abs().amax(0).clamp(min=1e-6), weight.abs().amax(0).clamp(min=1e-9)
    din = ax ** alpha / aw ** (1 - alpha)
    din = din / din.log().mean().exp()
    xs, weight = xs / din, weight * din
    if width != f:                                          # padded columns are zero, with divisor 1
        xs, weight, mu = pad_in(xs, width), pad_in(weight, width), pad_in(mu, width)
        din = F.pad(din, (0, width - f), value=1.0)
    M, w = width // SLICE, SLICE
    b = TileBank(name, M, w, gain, f, None, None, torch.ones(M, D, device=x.device), hadamard(w).to(x.device), mu, wmu, din)
    b.sc = quantile(b.rotate(xs).abs(), in_q).clamp(min=1e-6)
    wr = torch.einsum("mjk,dmj->mkd", b.Q.expand(M, w, w), weight.view(D, M, w)) * b.sc.view(M, w, 1)
    b.W0 = torch.stack([wr, -wr], 2).reshape(M, 2 * w, D).contiguous()          # lines 2j (+) and 2j + 1 (-)
    sub = xs[torch.linspace(0, xs.shape[0] - 1, min(n_scale, xs.shape[0]), device=xs.device).long()]
    u = b.units_exact(b.zoomed(sub)[0])
    b.fs = torch.stack([quantile((u[:, m] @ b.W0[m]).abs(), None).clamp(min=1e-6) for m in range(M)])
    return b.fit_to_lanes()


@torch.no_grad()
def refit(b, x, y, iters=200, ridge=1e-4, rho=0.1, chunk=8192):
    """Step 7: min ||code(x) W - y||^2 with |W| inside the range limit, by ADMM, all outputs at once.
    y is the original output minus W mu. Returns the error on (x, y) before and after."""
    dev, D = x.device, y.shape[1]
    K = b.M * 2 * b.w
    G = torch.zeros(K, K, dtype=torch.float64, device=dev)
    P = torch.zeros(K, D, dtype=torch.float64, device=dev)
    for c in range(0, x.shape[0], chunk):
        zs, s = b.zoomed(b.pre(x[c:c + chunk]))
        phi = (b.units(zs) * s[..., None]).flatten(1).double()
        G += phi.T @ phi
        P += phi.T @ y[c:c + chunk].double()
    yy = (y.double() ** 2).sum()
    lim = b.limits().repeat_interleave(2 * b.w, 0).double().float()
    dm = G.diagonal().mean()
    r = rho * dm
    chol = torch.linalg.cholesky(G + (ridge * dm + r) * torch.eye(K, dtype=torch.float64, device=dev)).float()
    pf, rf = P.float(), float(r)
    Z = torch.maximum(torch.minimum(b.W.reshape(K, D).float(), lim), -lim)
    U = torch.zeros_like(Z)

    def error(w):
        w = w.double()
        return ((w * (G @ w)).sum() - 2 * (w * P).sum() + yy).item() / yy.item()

    before = error(Z)
    for _ in range(iters):
        W = torch.cholesky_solve(pf + rf * (Z - U), chol)
        Z = torch.maximum(torch.minimum(W + U, lim), -lim)
        U = U + W - Z
    after = error(Z)
    b.W0 = Z.reshape(b.M, 2 * b.w, D).contiguous()
    b.fit_to_lanes()
    return before, after


@torch.no_grad()
def convert(name, weight, xc, yc, xh, yh, bias=None, gains=GAINS, iters=200, log=print):
    """Convert at every gain and keep the gain with the lowest error on the hold inputs.
    (xc, yc) are calibration inputs and original outputs with the bias, (xh, yh) the hold set.
    Returns (TileBank, {gain: errors})."""
    t0 = time.time()
    D, f = weight.shape
    base = build(name, weight, xc, gains[0])
    bias = None if bias is None else bias.float().to(xc.device)
    add = 0.0 if bias is None else bias
    y_fit = yc - add - base.Wmu
    x_fit = pad_in(xc, base.M * base.w)
    rows, best = {}, None
    for g in gains:
        b = copy.copy(base)
        b.gain = g
        b.fit_to_lanes()
        share, power = b.clipped()
        h0 = nmse(b.read(xh) + add, yh)
        e0, e1 = refit(b, x_fit, y_fit, iters=iters)
        h1 = nmse(b.read(xh) + add, yh)
        rows[f"{g:.0f}"] = dict(gain=g, clip_share=share, clip_power=power, hold_nmse_clamped=h0, cal_nmse_before=e0,
                                cal_nmse_refit=e1, hold_nmse_refit=h1)
        log(f"  [{name}] gain {g:4.0f}: {share:.4f} of weights over range; hold error {h0:.2e}, after refit {h1:.2e}")
        if best is None or h1 < best[0]:
            best = (h1, g, b)
    b = best[2]
    b.bias = bias
    log(f"  [{name}] {D} x {f} on {tiles_of(D, f)} tiles; gain {best[1]:.0f}, hold error {best[0]:.2e} ({time.time() - t0:.0f}s)")
    return b, rows


def rounded(weight, bits):
    """The comparison: weight [D, F] rounded to the nearest of 2^bits levels, one scale per output."""
    top = 2 ** (bits - 1) - 1
    s = weight.abs().amax(1, keepdim=True).clamp(min=1e-12) / top
    return (weight / s).round().clamp(-top, top) * s


def counts(b):
    """Hardware-side counts of one converted matrix."""
    D = b.W0.shape[-1]
    n = tiles_of(D, b.F_real)
    return dict(tiles=n, weights=D * b.F_real, synapses=n * LINES * LANES, slices=b.M,
                unused_share=1 - D * b.F_real / (n * SLICE * SLICE))
