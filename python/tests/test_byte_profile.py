"""ByteProfile: bit-exact when off, each field's arithmetic alone, and the mean step against MSS."""

import math
import pickle

import numpy as np
import pytest

from ktram_neural_core import ByteDevice, ByteProfile, Core, MSSDevice, MSSProfile

MSS = MSSProfile()
VW = 0.30          # write voltage of the symmetric pair


def logistic(z):
    return 1.0 / (1.0 + math.exp(-z))


class FixedRng:
    """Hands out preset uniforms and counts the draws."""

    def __init__(self, *us):
        self.us, self.draws = list(us), 0

    def random(self):
        self.draws += 1
        return self.us.pop(0)


class NoRng:
    def __getattr__(self, name):
        raise AssertionError(f"the device drew a random number ({name})")


# ----- off -----

def test_bit_exact_when_off():
    """20,000 random pulses: no profile, the default profile, and the original arithmetic."""
    rng = np.random.default_rng(11)
    for i in range(20000):
        g0 = int(rng.integers(1, 256))
        dV = float((rng.random() - 0.5) * 8)
        if i % 5 == 0:
            dV = round(dV * 2) / 2                       # exact .5 boundaries
        plain, off = ByteDevice(g0), ByteDevice(g0, ByteProfile(), NoRng())
        plain.drive(dV, 1e-6)
        off.drive(dV, 1e-6)
        want = min(255, max(1, g0 + math.floor(dV + 0.5)))
        assert plain._g == off._g == want
        assert type(plain._g) is type(off._g) is int
        assert plain.g() == off.g() == float(want)


def test_bit_exact_when_off_over_a_pulse_train():
    rng = np.random.default_rng(12)
    plain, off = ByteDevice(128), ByteDevice(128, ByteProfile(), NoRng())
    for dV in (rng.random(20000) - 0.5) * 8:
        plain.drive(float(dV), 1e-6)
        off.drive(float(dV), 1e-6)
        assert plain._g == off._g


def test_create_when_off_matches_and_draws_the_same():
    r1, r2 = np.random.default_rng(3), np.random.default_rng(3)
    a = [ByteDevice.create(0.5, 0.25, r1) for _ in range(500)]
    b = [ByteDevice.create(0.5, 0.25, r2, ByteProfile()) for _ in range(500)]
    assert [d._g for d in a] == [d._g for d in b]
    assert r1.random() == r2.random()


def test_profile_reaches_the_device_through_core():
    core = Core(num_lanes=1, spaces_per_lane=1, crossbar_rows=2, crossbar_cols=2,
                model="byte", seed=0, profile=ByteProfile(frac_bits=2))
    dev = core._lanes[0].spaces[0].a.device_at(0)
    assert dev._scale == 4


def test_wrong_profile_and_missing_rng_are_errors():
    with pytest.raises(TypeError):
        ByteDevice(128, MSSProfile())
    with pytest.raises(ValueError):
        ByteDevice(128, ByteProfile(stochastic=True))


def test_state_without_profile_attributes_still_drives():
    """A device unpickled from a snapshot older than ByteProfile has only ``_g``."""
    d = ByteDevice(128)
    assert d.__dict__ == {"_g": 128}
    d = pickle.loads(pickle.dumps(d))
    d.drive(1.0, 1e-6)
    assert d.g() == 129.0


# ----- each field alone -----

def test_stochastic_alone():
    p = ByteProfile(stochastic=True)
    # u = 1.25: floor 1, fraction 0.25. A uniform below the fraction adds one.
    for dV, uniform, dg in ((1.25, 0.24, 2), (1.25, 0.25, 1), (-1.25, 0.74, -1), (-1.25, 0.75, -2),
                            (0.3, 0.29, 1), (0.3, 0.31, 0), (2.0, 0.0, 2)):
        rng = FixedRng(uniform)
        d = ByteDevice(100, p, rng)
        d.drive(dV, 1e-6)
        assert d._g == 100 + dg, (dV, uniform)
        assert rng.draws == 1


def test_stochastic_mean_is_the_step():
    rng = np.random.default_rng(5)
    p = ByteProfile(stochastic=True)
    n = 20000
    for u in (0.1, 0.5, 1.7, -0.4):
        total = 0
        for _ in range(n):
            d = ByteDevice(128, p, rng)
            d.drive(u, 1e-6)
            total += d._g - 128
        f = u - math.floor(u)
        assert abs(total / n - u) < 5 * math.sqrt(f * (1 - f) / n)


def test_proportional_alone():
    p = ByteProfile(proportional=True)
    for g0 in range(1, 256):
        for dV in (5.0, -5.0, 0.0):
            d = ByteDevice(g0, p, NoRng())
            d.drive(dV, 1e-6)
            factor = (255 - g0) / 127 if dV > 0 else (g0 - 1) / 127
            want = min(255, max(1, g0 + math.floor(dV * factor + 0.5)))
            assert d._g == want
    for dV in (-3.0, -1.0, 1.0, 3.0):                    # equal to the byte step at mid-range
        d, plain = ByteDevice(128, p), ByteDevice(128)
        d.drive(dV, 1e-6)
        plain.drive(dV, 1e-6)
        assert d._g == plain._g


def test_rate_alone():
    barrier, vt, alpha = 0.27, MSS.vt, 0.1
    p = ByteProfile(rate=(barrier, vt, alpha))
    for dV in (-0.4, -0.3, -0.27, -0.1, 0.0, 0.1, 0.27, 0.3, 0.4):
        step = np.sign(dV) * 127 * alpha * logistic((abs(dV) - barrier) / vt)
        for g0 in (100, 128, 200):
            d = ByteDevice(g0, p, NoRng())
            assert d._step(dV) == pytest.approx(step, rel=1e-12, abs=1e-15)
            d.drive(dV, 1e-6)
            assert d._g == g0 + math.floor(step + 0.5)


def test_frac_bits_alone():
    d = ByteDevice(128, ByteProfile(frac_bits=2), NoRng())
    assert (d._g, d.g()) == (512, 128.0)
    d.drive(0.25, 1e-6)                                  # one state unit
    assert (d._g, d.g()) == (513, 128.25)
    d.drive(0.1, 1e-6)                                   # 0.4 state units round to none
    assert d.g() == 128.25
    d.drive(-1.5, 1e-6)
    assert d.g() == 126.75
    d.set_g(77.25)
    assert d.g() == 77.25
    d.drive(1000.0, 1e-6)
    assert (d._g, d.g()) == (1020, 255.0)
    d.drive(-1000.0, 1e-6)
    assert (d._g, d.g()) == (4, 1.0)


def test_read_floor_alone():
    # 1/254 is the byte device's own floor.
    d = ByteDevice(128, ByteProfile(read_floor=1 / 254))
    assert d.g() == 128.0
    # 1/9 is the default MSS profile's: both models then give the same divider read.
    p = ByteProfile(read_floor=1 / 9)
    for ga, gb in ((1, 255), (1, 1), (60, 200), (255, 128)):
        a, b = ByteDevice(ga, p, NoRng()), ByteDevice(gb, p, NoRng())
        ma, mb = (MSSDevice((g - 1) / 254, MSS, None) for g in (ga, gb))
        y = (a.g() - b.g()) / (a.g() + b.g())
        assert y == pytest.approx((ma.g() - mb.g()) / (ma.g() + mb.g()), abs=1e-12)
        assert a.g() - b.g() == pytest.approx(ga - gb)   # a difference read does not see the floor
    # Writes are those of the plain device; the state round-trips through set_g.
    for g0 in range(1, 256):
        d, plain = ByteDevice(g0, p), ByteDevice(g0)
        d.set_g(d.g())
        assert d._g == g0
        d.drive(-3.2, 1e-6)
        plain.drive(-3.2, 1e-6)
        assert d._g == plain._g
        assert d.GMIN <= d.g() <= d.GMAX


# ----- all write fields on, against MSS -----

def _mean_step_byte(g0, dV, alpha, n, rng):
    p = ByteProfile(stochastic=True, proportional=True, rate=(MSS.Von, MSS.vt, alpha), frac_bits=2)
    s = np.empty(n)
    for i in range(n):
        d = ByteDevice(g0, p, rng)
        d.drive(dV, 1e-6)
        s[i] = d.g() - g0
    return s.mean(), s.std() / math.sqrt(n)


def _mean_step_mss(g0, dV, alpha, n, rng):
    x0 = (g0 - 1) / 254
    s = np.empty(n)
    for i in range(n):
        d = MSSDevice(x0, MSS, rng)
        d.drive(dV, alpha * MSS.tau)
        s[i] = 254 * (d.x - x0)
    return s.mean(), s.std() / math.sqrt(n)


# MSSDevice rounds a normal draw to a whole switch count, and its mean leaves its own rate law in
# two corners when the expected count is around one switch or fewer (a pulse of 0.002 tau).
# Within ~45 byte units of the rail the pulse drives toward, the rounding suppresses switching and
# the mean is low. Exactly on the opposite rail, negative counts clip at x = 0 or 1 and the mean is
# high (0.402 against 0.388 byte units). ByteProfile follows the rate law in both, so the
# short-pulse cases leave those corners out; the long-pulse cases cover the range.
@pytest.mark.parametrize("alpha, rooms", [
    (0.002, (246, 220, 160, 127, 90, 60)),
    (0.1, (254, 190, 127, 64, 30, 10, 4, 0)),
])
@pytest.mark.parametrize("sign", (1, -1))
def test_mean_step_matches_mss(alpha, rooms, sign):
    """``rooms`` = byte units left to the rail the pulse drives toward."""
    rng = np.random.default_rng(21)
    n = 8000
    for room in rooms:
        g0 = 255 - room if sign > 0 else 1 + room
        mb, sb = _mean_step_byte(g0, sign * VW, alpha, n, rng)
        mm, sm = _mean_step_mss(g0, sign * VW, alpha, n, rng)
        law = sign * room * alpha * logistic((VW - MSS.Von) / MSS.vt)
        assert abs(mb - mm) <= 4.5 * math.hypot(sb, sm), (room, mb, mm)
        assert abs(mb - law) <= 4.5 * sb + 1e-12, (room, mb, law)
