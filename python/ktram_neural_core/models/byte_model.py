"""Byte device model. From ByteNode.java — conductance quantized to an unsigned byte [1,255].

The update is round(dV) with Java half-up rounding, so it is 0 for |dV|<0.5, +-1 for
0.5<=|dV|<1.5, etc. ``dt`` is ignored. The state is always integer-valued; the Java
``(byte)`` cast on the init float truncates toward zero, which ``int(...)`` reproduces.

``ByteProfile`` holds optional changes to that arithmetic that make the mean step track the
MSS model. Every field is off by default, and the default profile is the plain byte device:
same states, no random draws.
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .base import Device, clamp, init_conductance, java_round


@dataclass
class ByteProfile:
    """Optional MSS-congruent behavior for the byte device. Defaults = the plain byte device.

    With ``proportional`` and ``rate`` on, the mean step is
    ``(255 - g) * alpha * logistic((dV - barrier) / vt)`` upward and
    ``(g - 1) * alpha * logistic((-dV - barrier) / vt)`` downward: the mean of
    ``MSSDevice.drive`` at ``x = (g - 1) / 254``, without the opposite-direction term. The
    variance of the MSS draw is not modeled; the only randomness is the rounding.
    """
    stochastic: bool = False    # round the step u to floor(u) + Bernoulli(u - floor(u)); one uniform per drive
    proportional: bool = False  # scale up-steps by (255 - g)/127 and down-steps by (g - 1)/127
    # (barrier, vt, alpha), volts, volts, pulse/tau: dV is replaced by
    # sign(dV) * 127 * alpha * logistic((|dV| - barrier) / vt)
    rate: Optional[Tuple[float, float, float]] = None
    frac_bits: int = 0          # state resolution: units of 2^-frac_bits of a byte unit
    # Lowest conductance over the conductance range, as the divider read sees it. None keeps the
    # byte device's 1/254; the default MSSProfile's is 1/9. Shifts g(), never the write step.
    read_floor: Optional[float] = None


class ByteDevice(Device):
    GMIN = 1
    GMAX = 255

    # Class-level defaults, so that a device without a profile (or unpickled from a snapshot
    # older than ByteProfile) carries only its integer state.
    _p = None
    _rng = None
    _scale = 1        # state units per byte unit, 2^frac_bits
    _offset = 0.0     # g() minus the byte-unit state; nonzero only with a read_floor

    def __init__(self, g, profile=None, rng=None):
        """``g`` is the state in byte units, 1..255."""
        if profile is not None:
            if not isinstance(profile, ByteProfile):
                raise TypeError(f"the byte model takes a ByteProfile, got {type(profile).__name__}")
            if profile.stochastic and rng is None:
                raise ValueError("a stochastic ByteProfile needs an rng")
            self._p = profile
            self._rng = rng
            self._scale = 2 ** profile.frac_bits
            if profile.read_floor is not None:
                self._offset = 254 * profile.read_floor - 1
                self.GMIN = ByteDevice.GMIN + self._offset
                self.GMAX = ByteDevice.GMAX + self._offset
        self._g = int(g * self._scale)

    def g(self):
        return self._g / self._scale + self._offset

    def set_g(self, g):
        g = clamp(g, self.GMIN, self.GMAX)
        if self._offset:
            g = round(g - self._offset, 9)   # so set_g(g()) survives the subtraction's float error
        self._g = int(g * self._scale)

    def _step(self, dV):
        """The profile's step in state units, before rounding."""
        p = self._p
        u = dV
        if p.rate is not None:
            barrier, vt, alpha = p.rate
            s = 127.0 * alpha / (1.0 + math.exp(-(abs(dV) - barrier) / vt))
            u = s if dV > 0 else (-s if dV < 0 else 0.0)
        if p.proportional:
            room = 255 * self._scale - self._g if u > 0 else self._g - self._scale
            return u * room / 127.0          # room is already in state units
        return u * self._scale

    def drive(self, dV, dt):
        if self._p is None:
            dg = java_round(dV)
        else:
            u = self._step(dV)
            if self._p.stochastic:
                dg = math.floor(u)
                dg += self._rng.random() < u - dg
            else:
                dg = java_round(u)
        self._g = int(clamp(self._g + dg, self._scale, 255 * self._scale))

    @classmethod
    def create(cls, mean, rand_var, rng, profile=None):
        g = init_conductance(cls.GMIN, cls.GMAX, mean, rand_var, rng)
        # The constructor truncates toward zero, matching Java's (byte) cast (on the finer
        # grid when the profile has fractional bits).
        return cls(g, profile, rng)
