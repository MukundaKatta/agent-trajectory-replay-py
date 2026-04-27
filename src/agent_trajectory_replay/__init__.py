"""agent_trajectory_replay -- replay and diff agent event trajectories.

Public API:
    summarize_trajectory(events) -> TrajectorySummary
    diff_trajectories(left, right) -> list[StepDiff]
    replay_trajectory(events, handlers) -> dict
"""

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional


@dataclass(frozen=True)
class TrajectorySummary:
    steps: int
    tool_calls: int
    errors: int
    final_output: Optional[str] = None


@dataclass(frozen=True)
class StepDiff:
    index: int
    left: Optional[dict]
    right: Optional[dict]


_VOLATILE_KEYS = ("timestamp", "duration_ms", "durationMs", "ts")


def _normalize(event: Any) -> Optional[dict]:
    if event is None:
        return None
    if not isinstance(event, dict):
        return {"value": event}
    return {k: v for k, v in event.items() if k not in _VOLATILE_KEYS}


def summarize_trajectory(events: Iterable[Any]) -> TrajectorySummary:
    events = list(events)
    final = next((e for e in reversed(events) if isinstance(e, dict) and e.get("type") == "final"), None)
    return TrajectorySummary(
        steps=len(events),
        tool_calls=sum(1 for e in events if isinstance(e, dict) and e.get("type") == "tool_call"),
        errors=sum(1 for e in events if isinstance(e, dict) and e.get("type") == "error"),
        final_output=final.get("content") if isinstance(final, dict) else None,
    )


def diff_trajectories(left: Iterable[Any], right: Iterable[Any]) -> list[StepDiff]:
    """Diff two trajectories step-by-step. Volatile keys (timestamp, duration_ms)
    are ignored. Returns the indices that differ.
    """
    left = list(left)
    right = list(right)
    out: list[StepDiff] = []
    length = max(len(left), len(right))
    for i in range(length):
        a = _normalize(left[i]) if i < len(left) else None
        b = _normalize(right[i]) if i < len(right) else None
        if a != b:
            out.append(StepDiff(index=i, left=a, right=b))
    return out


def replay_trajectory(
    events: Iterable[Any],
    handlers: Optional[dict[str, Callable[[Any, dict], None]]] = None,
) -> dict:
    """Replay events through per-type handlers. Returns the accumulated state dict.

    handlers = {"tool_call": fn(event, state), "final": fn(event, state), ...}
    Unhandled event types are silently skipped.
    """
    handlers = handlers or {}
    state: dict = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        t = event.get("type")
        h = handlers.get(t) if t else None
        if h:
            h(event, state)
    return state


__version__ = "0.1.0"
__all__ = [
    "summarize_trajectory",
    "diff_trajectories",
    "replay_trajectory",
    "TrajectorySummary",
    "StepDiff",
]
