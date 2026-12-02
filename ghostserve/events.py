"""Mendset event system: decoupled publish/subscribe for all components.

Usage:
    bus = EventBus()
    bus.on("fault_injected", lambda e: print(e))
    bus.emit(GhostServeEvent("fault_injected", rank=2, data={"layer": 5}))
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class GhostServeEvent:
    """A single event in the Mendset system.

    Every action (backup, inject, detect, correct, recover) emits one of
    these. The UI renders events. Logging prints events. Testing asserts
    events.
    """

    event_type: str  # e.g., "fault_injected", "backup_complete"
    timestamp: float = field(default_factory=time.time)
    rank: int = -1  # which TP rank (-1 = all ranks)
    pp_rank: int = 0  # which PP stage (0..pp_size-1)
    node_rank: int = 0  # which physical node (0..nnodes-1)
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GhostServeEvent":
        """Reconstruct from a dict (e.g., received via ZMQ forwarding)."""
        return cls(
            event_type=d.get("event_type", "unknown"),
            timestamp=d.get("timestamp", time.time()),
            rank=d.get("rank", -1),
            pp_rank=d.get("pp_rank", 0),
            node_rank=d.get("node_rank", 0),
            data=d.get("data", {}),
        )


class EventBus:
    """Decoupled publish/subscribe for all Mendset components."""

    def __init__(self) -> None:
        self._listeners: Dict[str, List[Callable]] = defaultdict(list)
        self._history: List[GhostServeEvent] = []
        self._max_history: int = 1000

    def on(self, event_type: str, callback: Callable) -> None:
        """Subscribe to events. Use ``"*"`` for wildcard (all events)."""
        self._listeners[event_type].append(callback)

    def off(self, event_type: str, callback: Callable) -> None:
        """Unsubscribe."""
        try:
            self._listeners[event_type].remove(callback)
        except ValueError:
            pass

    def emit(self, event: GhostServeEvent) -> None:
        """Publish an event to all subscribers."""
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history.pop(0)
        for cb in self._listeners.get(event.event_type, []):
            cb(event)
        for cb in self._listeners.get("*", []):
            cb(event)

    def recent(
        self,
        n: int = 10,
        event_type: Optional[str] = None,
        pp_rank: Optional[int] = None,
        node_rank: Optional[int] = None,
    ) -> List[GhostServeEvent]:
        """Get recent events, optionally filtered by type/pp_rank/node_rank."""
        result = self._history
        if event_type:
            result = [e for e in result if e.event_type == event_type]
        if pp_rank is not None:
            result = [e for e in result if e.pp_rank == pp_rank]
        if node_rank is not None:
            result = [e for e in result if e.node_rank == node_rank]
        return result[-n:]

    def clear_history(self) -> None:
        """Clear the event history ring buffer."""
        self._history.clear()
