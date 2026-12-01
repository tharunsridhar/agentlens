"""UTC timestamps with sub-millisecond resolution.

``datetime.now`` only ticks every 15 ms on some Windows Python builds, which would give
several spans the same start time. Anchoring ``perf_counter`` to the wall clock once keeps
timestamps precise and monotonic.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

_ANCHOR_WALL = datetime.now(UTC)
_ANCHOR_PERF = time.perf_counter()


def utc_now() -> datetime:
    """Return the current timezone-aware UTC time."""
    return _ANCHOR_WALL + timedelta(seconds=time.perf_counter() - _ANCHOR_PERF)
