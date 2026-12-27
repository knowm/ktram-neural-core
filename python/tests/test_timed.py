"""The timed-lane path: the ramp sweep sender, the dwell codes, and the dwell receiver.

Tests assert the mechanism (what a trip step, a record, the charge sum and the one-pulse write
are) and pin a small seeded battery, so a change to any of them shows up here.
"""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ktram_neural_core.torch import Classifier, NoiseParams  # noqa: E402
from ktram_neural_core.torch._lane import GMAX, GMIN  # noqa: E402
from ktram_neural_core.torch.timed import (  # noqa: E402
    DwellClassifier, dwell_from_record, dwell_from_stream, dwell_from_trip, encode_float,
    order_dwell, record, stream, sweep, sweep_dwell)

L, K, S = 6, 4, 8


def _rand_aats(n, rng, none_frac=0.25):
    a = rng.integers(0, S, size=(n, K))
    return torch.from_numpy(np.where(rng.random((n, K)) < none_frac, -1, a))


def test_classifier_paths_inherited_bitexact():
    """read / read_sampled / adapt on a DwellClassifier are Classifier's own."""
    rng = np.random.default_rng(0)
    a = _rand_aats(32, rng)
    tgt = torch.from_numpy(rng.integers(0, L, size=(32, 1)))
    base = Classifier(L, K, S, init="medium", seed=5, Vt=0.0, N=3)
    timed = DwellClassifier(L, K, S, init="medium", seed=5, Vt=0.0, N=3)
    assert torch.equal(base.read(a), timed.read(a))
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    assert torch.equal(base.read_sampled(a, 0.02, generator=g1), timed.read_sampled(a, 0.02, generator=g2))
    for b in range(8):
        assert torch.equal(base.adapt(a[b:b + 1], tgt[b:b + 1]), timed.adapt(a[b:b + 1], tgt[b:b + 1]))
    assert torch.equal(base.ga, timed.ga) and torch.equal(base.gb, timed.gb)


def test_sweep_single_cut_equals_read():
    """A one-step sweep is the bank's own read at Vt = 0 (the ramp's last level)."""
    rng = np.random.default_rng(1)
    a = _rand_aats(16, rng)
    bank = Classifier(L, K, S, init="medium", seed=2, Vt=0.0, N=None)
    trip = sweep(bank, a, 1, mode="clean")
    out = bank.read(a)
    pres = torch.zeros(16, L + 1, dtype=torch.bool).scatter_(-1, torch.where(out >= 0, out, torch.full_like(out, L)), True)[:, :L]
    assert torch.equal(trip > 0, pres)
    assert bank.Vt == 0.0 and bank.N is None


def test_clean_trip_is_monotone_in_y():
    """Clean trips come in y order: a higher y never trips later (design check via read_y)."""
    rng = np.random.default_rng(2)
    a = _rand_aats(16, rng)
    bank = Classifier(L, K, S, init="medium", seed=3)
    T = 32
    trip = sweep(bank, a, T, mode="clean")
    y = bank.read_y(a)
    for b in range(16):
        f = trip[b] > 0
        assert torch.equal(f, y[b] >= 0.0)
        tt, yy = trip[b][f], y[b][f]
        order = torch.argsort(yy, descending=True)
        assert (tt[order][1:] >= tt[order][:-1]).all()


def test_record_and_stream_round_trip():
    rng = np.random.default_rng(3)
    T = 32
    trip = torch.from_numpy(rng.integers(0, T + 1, size=(20, 3, L)))
    d = dwell_from_trip(trip, T)
    assert torch.equal(dwell_from_record(record(trip), T, (3, L)), d)
    assert torch.equal(dwell_from_stream(stream(trip), T, (3, L)), d)
    for s in (2, 4, 8):
        assert torch.equal(dwell_from_record(record(trip, s), T, (3, L), s), dwell_from_trip(trip, T, s))
    assert torch.equal(dwell_from_trip(trip, T, T) > 0, trip > 0)        # s = T is the set
    assert (dwell_from_trip(trip, T, T)[trip > 0] == T).all()


def test_order_dwell():
    trip = torch.tensor([[[3, 0, 1, 3]]])
    assert torch.equal(order_dwell(trip), torch.tensor([[[2, 0, 3, 1]]]))


def test_read_dwell_is_the_charge_sum():
    rng = np.random.default_rng(4)
    rx = DwellClassifier(L, K, S, init="medium", seed=7, Vt=0.0, N=None)
    T = 16
    dwell = torch.from_numpy(rng.integers(0, T + 1, size=(5, K, S)))
    y, m = rx.read_dwell_y(dwell, T, gain=0.5)
    diff = (rx.ga - rx.gb).double().reshape(L, -1)
    expect = 0.5 * (dwell.double().reshape(5, -1) @ diff.T) / (255 * T * K)
    assert torch.allclose(y, expect.clamp(-1, 1))
    y2, _ = rx.read_dwell_y(dwell, T, gain=0.5, clock=2.0)
    y2g, _ = rx.read_dwell_y(dwell, T, gain=1.0)
    assert torch.allclose(y2, y2g)                                        # twice the clock = twice the charge
    y3, _ = rx.read_dwell_y(dwell, T, gain=0.5, leak=1e-9)
    assert torch.allclose(y, y3, atol=1e-6)


def test_adapt_dwell_touches_only_active_lines():
    rng = np.random.default_rng(5)
    rx = DwellClassifier(L, K, S, init="medium", seed=8, Vt=0.0, N=1)
    T = 16
    dwell = torch.zeros(1, K, S, dtype=torch.int64)
    dwell[0, 0, 2] = T
    dwell[0, 1, 5] = T // 2
    ga0, gb0 = rx.ga.clone(), rx.gb.clone()
    rx.adapt_dwell(dwell, torch.tensor([[1]]), T)
    changed = (rx.ga != ga0) | (rx.gb != gb0)
    assert changed[:, 0, 2].any() or changed[:, 1, 5].any()
    mask = torch.zeros(K, S, dtype=torch.bool)
    mask[0, 2] = mask[1, 5] = True
    assert not changed[:, ~mask].any()
    assert rx.ga.min() >= 1 and rx.ga.max() <= 255
    rx2 = DwellClassifier(L, K, S, init="medium", seed=8, Vt=0.0, N=1)
    rx2.adapt_dwell(dwell, torch.tensor([[1]]), T, scale_updates=True)
    assert torch.equal(rx2.ga[:, 0, 2], rx.ga[:, 0, 2])                   # full-frame line: same write
    assert torch.equal(rx2.gb[:, 0, 2], rx.gb[:, 0, 2])
    # The half-frame line gets a different write. Note: each instruction's fractional pulse
    # is rounded half-up on its own, so a half pulse of +1 rounds to 1 and of -1 to 0; the
    # scaled write is biased upward, not simply half the unscaled one.
    assert not (torch.equal(rx2.ga[:, 1, 5], rx.ga[:, 1, 5]) and torch.equal(rx2.gb[:, 1, 5], rx.gb[:, 1, 5]))


def test_encoder_levels_and_sign():
    T = 16
    x = torch.tensor([[0.0, 0.5, -0.5, 2.0, -3.0]])
    trip = encode_float(x, T, scale=2.0)                     # [1, 10, 1]
    d = dwell_from_trip(trip, T)[0, :, 0]
    # zero: both lines off; 0.5 -> level 4 on the + line; -0.5 -> level 4 on the - line;
    # 2.0 -> full T on +; -3.0 clips to T on -.
    assert d.tolist() == [0, 0, 4, 0, 0, 4, T, 0, 0, T]
    # a larger magnitude trips earlier
    assert trip[0, 6, 0] < trip[0, 2, 0]


def test_sweep_dwell_single_cut_equals_read_dwell():
    rng = np.random.default_rng(6)
    rx = DwellClassifier(L, K, S, init="medium", seed=9, Vt=0.0, N=None)
    T = 16
    dwell = torch.from_numpy(rng.integers(0, T + 1, size=(8, K, S)))
    trip = sweep_dwell(rx, dwell, T, 1, mode="clean", gain=4.0)
    out = rx.read_dwell(dwell, T, gain=4.0)
    pres = torch.zeros(8, L + 1, dtype=torch.bool).scatter_(-1, torch.where(out >= 0, out, torch.full_like(out, L)), True)[:, :L]
    assert torch.equal(trip > 0, pres)


def test_adapt_dwell_write_dwell_pulses_scale_with_dwell():
    """write='dwell': a unit held for d clocks receives ceil(d / tick) unit pulses of the lane's
    delta; full-frame dwell at tick 1 is T pulses; tick T makes it the default single pulse."""
    T = 64
    mk = lambda: DwellClassifier(2, 3, 1, init="medium", seed=5, Vt=-1.0, N=1)
    dwell = torch.tensor([[[T], [T // 2], [0]]], dtype=torch.int64)       # [1, K=3, S=1]
    base = mk()
    frame = copy.deepcopy(base); frame.adapt_dwell(dwell, torch.tensor([[1]]), T)
    dw = copy.deepcopy(base); dw.adapt_dwell(dwell, torch.tensor([[1]]), T, write="dwell", tick=T)
    assert torch.equal(dw.ga, frame.ga) and torch.equal(dw.gb, frame.gb)
    d1 = copy.deepcopy(base); d1.adapt_dwell(dwell, torch.tensor([[1]]), T, write="dwell", tick=1)
    da_frame = (frame.ga - base.ga)[:, 0, 0]
    da_1 = (d1.ga - base.ga)
    # line 0 (full frame): T pulses before the clamp; line 1 (half): T/2; line 2 (off): none.
    moved = da_frame != 0
    assert moved.any()
    exp0 = (base.ga[:, 0, 0] + T * da_frame).clamp(GMIN, GMAX) - base.ga[:, 0, 0]
    exp1 = (base.ga[:, 1, 0] + (T // 2) * da_frame).clamp(GMIN, GMAX) - base.ga[:, 1, 0]
    assert torch.equal(da_1[:, 0, 0], exp0)
    assert torch.equal(da_1[:, 1, 0], exp1)
    assert torch.equal(da_1[:, 2, 0], torch.zeros_like(da_1[:, 2, 0]))


def test_pinned_seeded_outputs():
    """A seeded sender and a taught receiver, pinned. The values are those of the code the
    Chapter 9 results were produced with; a mismatch means those results no longer reproduce."""
    noise = NoiseParams(v_cmp=200e-6)
    aat = torch.tensor([[0, 3, -1, 7], [5, 1, 2, 6], [4, -1, 0, 2]])
    tx = DwellClassifier(6, 4, 8, init="low_noise", seed=5, noise=noise)
    assert sweep(tx, aat, 32, mode="clean").tolist() == [
        [0, 0, 31, 8, 16, 1], [0, 0, 30, 32, 0, 2], [0, 25, 3, 0, 20, 22]]
    assert sweep(tx, aat, 32, generator=torch.Generator().manual_seed(1)).tolist() == [
        [0, 0, 32, 8, 16, 2], [0, 0, 30, 31, 0, 2], [0, 24, 4, 0, 21, 22]]

    x = torch.from_numpy(np.random.default_rng(7).normal(size=(64, 4)))
    target = x[:, :3].argmax(-1, keepdim=True)
    dwell = dwell_from_trip(encode_float(x, 32, 3.0), 32)
    rx = DwellClassifier(3, 8, 1, init="medium", seed=5, Vt=-1.0, N=1, noise=noise)
    for b in range(0, 64, 8):
        rx.adapt_dwell(dwell[b:b + 8], target[b:b + 8], 32, gain=4.0)
    assert rx.ga.squeeze(-1).tolist() == [
        [130, 114, 135, 130, 136, 135, 122, 126],
        [122, 131, 132, 120, 129, 118, 119, 114],
        [120, 126, 110, 139, 158, 91, 120, 127]]
    assert rx.gb.squeeze(-1).tolist() == [
        [98, 143, 136, 108, 149, 108, 141, 110],
        [117, 110, 121, 127, 142, 113, 121, 125],
        [131, 110, 114, 104, 121, 142, 122, 103]]
    assert rx.read_dwell(dwell[:16], 32, gain=4.0)[:, 0].tolist() == [
        0, 2, 2, 2, 0, 1, 0, 0, 2, 0, 0, 2, 2, 1, 2, 2]
    assert rx.read_dwell_sampled(dwell[:16], 32, 0.02, gain=0.25,
                                 generator=torch.Generator().manual_seed(2))[:, 0].tolist() == [
        2, 2, 0, 1, 2, 0, 0, 1, 0, 1, 1, 0, 2, 1, 2, 2]
    assert sweep_dwell(rx, dwell[:3], 32, 32, gain=4.0,
                       generator=torch.Generator().manual_seed(3)).tolist() == [
        [31, 32, 0], [0, 0, 31], [0, 32, 31]]
