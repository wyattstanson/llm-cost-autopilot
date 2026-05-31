"""Audit package — SQLite logger, metrics engine, record builder."""
from autopilot.audit.builder import build_record
from autopilot.audit.logger import (
    RequestRecord,
    log_request_async,
    read_all,
    read_recent,
)
from autopilot.audit.metrics import (
    DailyStats,
    ModelStats,
    SummaryStats,
    compute,
)

__all__ = [
    "RequestRecord", "log_request_async", "read_all", "read_recent",
    "build_record",
    "DailyStats", "ModelStats", "SummaryStats", "compute",
]
