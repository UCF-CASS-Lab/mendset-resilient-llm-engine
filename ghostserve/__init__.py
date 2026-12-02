"""Mendset: XOR erasure-coded KV cache resilience for vLLM.
"""

from .events import EventBus, GhostServeEvent
from .types import (
    CorrectionResult,
    FaultRecord,
    VerifyResult,
    WatchdogReport,
)

__version__ = "0.2.0"

__all__ = [
    "EventBus",
    "GhostServeEvent",
    "FaultRecord",
    "VerifyResult",
    "CorrectionResult",
    "WatchdogReport",
]
