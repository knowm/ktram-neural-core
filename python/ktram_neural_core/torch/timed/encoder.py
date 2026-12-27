"""The float encoder: a float vector to trip steps, the digital stand-in for the first bank's
input. Signed values go on two lines per dimension (positive part on unit 2d, negative part on
unit 2d + 1). Each magnitude is quantized to T levels against `scale` (values above it clip)
and a level-l value trips at step T - l + 1, so its dwell is l clocks. A zero never trips.
Output trips are shaped [B, K, 1]: K units at one layer index. In hardware this is a counter
counting down from T and one compare per line; it is the ramp's digital twin.
"""
import torch


def encode_float(x, T, scale, signed=True):
    x = x.double()
    if signed:
        parts = torch.stack([x.clamp(min=0), (-x).clamp(min=0)], dim=-1).reshape(x.shape[0], -1)
    else:
        parts = x.clamp(min=0)
    level = torch.ceil(parts / scale * T).clamp(max=T).to(torch.int64)
    trip = torch.where(level > 0, T - level + 1, torch.zeros_like(level))
    return trip.unsqueeze(-1)
