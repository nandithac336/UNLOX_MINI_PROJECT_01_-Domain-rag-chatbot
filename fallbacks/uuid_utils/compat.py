"""Minimal UUIDv7 (RFC 9562) generator with the same call signature LangChain/LangSmith use."""

import os
import threading
import time
import uuid

_lock = threading.Lock()
_last_ms = -1
_last_counter = 0


def uuid7(timestamp=None, nanos=None):
    """Return a UUID version 7.

    timestamp: optional Unix time in whole seconds; nanos: optional extra nanoseconds.
    Values created in the same millisecond keep increasing (monotonic), like the real library.
    """
    global _last_ms, _last_counter
    if timestamp is None:
        ms = time.time_ns() // 1_000_000
    else:
        ms = int(timestamp) * 1000 + int(nanos or 0) // 1_000_000
    with _lock:
        if ms <= _last_ms:  # same/older millisecond -> bump counter
            ms = _last_ms
            _last_counter += 1
            if _last_counter > 0xFFF:  # counter overflow -> move to next millisecond
                ms += 1
                _last_counter = int.from_bytes(os.urandom(2), "big") & 0x7FF
        else:
            _last_counter = int.from_bytes(os.urandom(2), "big") & 0x7FF
        _last_ms = ms
        counter = _last_counter
    rand_b = int.from_bytes(os.urandom(8), "big") & ((1 << 62) - 1)
    value = (
        ((ms & 0xFFFFFFFFFFFF) << 80)
        | (0x7 << 76)
        | (counter << 64)
        | (0x2 << 62)
        | rand_b
    )
    return uuid.UUID(int=value)
