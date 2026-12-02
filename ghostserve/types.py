"""Shared dataclasses for Mendset components.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class FaultRecord:
    """Record of a single injected fault."""

    fault_type: str  # "bit_flip", "multi_bit", "row_corrupt", "stuck_at",
    #                   "full_zero", "stale_read", "partial_collective"
    rank: int
    layer: int
    slot: int
    params: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    description: str = ""  # human-readable: "Flipped bit 11 in k_buffer[5][42]"


@dataclass
class VerifyResult:
    """Result of a watchdog integrity check."""

    clean: bool
    corrupted_rank: Optional[int] = None
    affected_layers: List[int] = field(default_factory=list)
    affected_chunks: List[int] = field(default_factory=list)
    num_bits_wrong: int = 0
    pct_corrupted: float = 0.0
    detection_latency_ms: float = 0.0


@dataclass
class CorrectionResult:
    """Result of a watchdog correction."""

    rank: int = -1
    layers_restored: List[int] = field(default_factory=list)
    chunks_restored: List[int] = field(default_factory=list)
    bytes_written: int = 0
    correction_latency_ms: float = 0.0
    verified_clean: bool = False


@dataclass
class WatchdogReport:
    """Combined detection + correction report."""

    fault: Optional[FaultRecord] = None
    detection: Optional[VerifyResult] = None
    correction: Optional[CorrectionResult] = None
    total_latency_ms: float = 0.0
