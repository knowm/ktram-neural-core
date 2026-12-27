"""PyTorch modules that take the place of a model's matrices.

StandinLinear        a converted matrix read in floating point (float stand-in)
LanesLinear          the same matrix read from taught lanes, clean or with read noise
RoundedLinear        the comparison: the original weights rounded to a few bits
ConvAsLinear         a convolution as unfold -> matrix -> fold
DepthwiseAsLinear    a depthwise convolution as one block-diagonal matrix
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import lanes
import tile


class StandinLinear(nn.Module):
    """`first` [D], if given, is a stored output used at sequence position 0 in place of the read."""

    def __init__(self, tb, first=None):
        super().__init__()
        self.tb, self.first = tb, first

    def product(self, h):
        """h [N, F] -> [N, D] without the bias."""
        return self.tb.read(h)

    @torch.no_grad()
    def forward(self, x):
        out = self.product(x.reshape(-1, x.shape[-1]).float())
        if self.tb.bias is not None:
            out = out + self.tb.bias
        out = out.view(*x.shape[:-1], -1)
        if self.first is not None and out.dim() == 3 and out.shape[1] > 1:
            out = out.clone()
            out[:, 0] = self.first.to(out.dtype)
        return out.to(x.dtype)


class LanesLinear(StandinLinear):
    def __init__(self, tb, pb, first=None, chunk=256):
        super().__init__(tb, first)
        self.pb, self.chunk, self.noisy, self.gen = pb, chunk, False, None

    def product(self, h):
        out = []
        for c in range(0, h.shape[0], self.chunk):
            d, s = lanes.encode(self.tb, h[c:c + self.chunk], h.device)
            level = self.pb.levels(d.transpose(0, 1), self.noisy, self.gen).transpose(0, 1)
            out.append(lanes.decode(level, self.tb, s))
        return torch.cat(out) + self.tb.Wmu


class RoundedLinear(nn.Module):
    def __init__(self, lin, bits):
        super().__init__()
        self.weight = tile.rounded(lin.weight.detach().float(), bits)
        self.bias = None if lin.bias is None else lin.bias.detach().float()

    def forward(self, x):
        return F.linear(x.float(), self.weight, self.bias).to(x.dtype)


class ConvAsLinear(nn.Module):
    """conv(x) == fold(lin(unfold(x))): each image patch is a token."""

    def __init__(self, conv):
        super().__init__()
        self.k, self.stride, self.padding, self.dilation = conv.kernel_size, conv.stride, conv.padding, conv.dilation
        weight = self.matrix(conv)
        self.lin = nn.Linear(weight.shape[1], weight.shape[0], bias=conv.bias is not None)
        with torch.no_grad():
            self.lin.weight.copy_(weight)
            if conv.bias is not None:
                self.lin.bias.copy_(conv.bias)

    def matrix(self, conv):
        assert conv.groups == 1, "a grouped convolution is not one matrix"
        return conv.weight.reshape(conv.out_channels, -1)

    def forward(self, x):
        B, _, H, W = x.shape
        cols = F.unfold(x, self.k, self.dilation, self.padding, self.stride)
        size = [(n + 2 * p - d * (k - 1) - 1) // s + 1
                for n, p, d, k, s in zip((H, W), self.padding, self.dilation, self.k, self.stride)]
        y = self.lin(cols.transpose(1, 2).reshape(-1, cols.shape[1]))
        return y.view(B, size[0] * size[1], -1).transpose(1, 2).reshape(B, -1, *size)


class DepthwiseAsLinear(ConvAsLinear):
    """Row c of the matrix holds channel c's kernel in its own k x k columns and zeros elsewhere."""

    def matrix(self, conv):
        assert conv.groups == conv.in_channels == conv.out_channels, "depthwise only"
        kernels = conv.weight.detach().reshape(conv.out_channels, 1, -1)
        return torch.block_diag(*kernels)


def get_module(root, path):
    for p in path.split("."):
        root = getattr(root, p)
    return root


def set_module(root, path, new):
    parent, _, name = path.rpartition(".")
    setattr(get_module(root, parent) if parent else root, name, new)
