"""timed — the timed-lane path: carry a lane's magnitude to the next bank as time.

A bank's rank cut is a falling ramp, so the step at which each lane trips already encodes its
output. The sender here keeps that step (`sweep`), the receiver turns it into **dwell**, the
number of clocks a unit stays on before the frame ends, and `DwellClassifier` integrates the
current of every enabled unit into the weighted sum. The sender's bank, its addresses and the
one-pulse write rule are the ones `Classifier` already has.

    trip  = sweep(sender, aat, T, generator=g)       # [B, G, L] trip steps, 0 = never tripped
    dwell = dwell_from_trip(trip, T)                 # clocks on, T - trip + 1
    out   = receiver.read_dwell(dwell, T, gain=4.0)  # rank cut of the integrated charge

`record` / `dwell_from_record` store the timing for banks that do not run in lockstep, `stream`
/ `dwell_from_stream` pass it live, and `encode_float` is the digital stand-in for a first bank.
Companion to "Chapter 9: An Address in Time" (examples/an-address-in-time). CPU only.
"""
from .encoder import encode_float
from .receiver import DwellClassifier
from .sender import (dwell_from_record, dwell_from_stream, dwell_from_trip, order_dwell, ramp,
                     record, stream, sweep, sweep_dwell)

__all__ = [
    "ramp", "sweep", "sweep_dwell",
    "dwell_from_trip", "order_dwell", "record", "dwell_from_record", "stream", "dwell_from_stream",
    "encode_float", "DwellClassifier",
]
