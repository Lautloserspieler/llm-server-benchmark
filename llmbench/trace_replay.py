"""Timestamped trace replay with fault injection and bounded memory.

Pure logic on the injectable clock of ``load_scheduler``; no network, no GPU.
A trace is a JSONL file with one request per line::

    {"offset_s": 0.25, "input_tokens": 512, "output_tokens": 128, "id": "r-17"}

``offset_s`` (required, non-decreasing, seconds from the start of the replay),
``input_tokens``, ``output_tokens`` and ``id`` (optional). The trace is read
lazily, so replay memory depends on ``max_concurrency + max_queue``, not on the
trace length: no per-request list is kept, results go to an optional callback and
into constant-size counters.

Replay contract (``TRACE_REPLAY_SCHEMA_VERSION`` 1):

* **Time and order**: entries are dispatched in file order at their stored
  offset. The largest dispatcher delay is reported as ``max_dispatch_lag_s``;
  ``within_tolerance`` is true while it stays <= ``tolerance_s``.
* **Size**: ``input_tokens``/``output_tokens`` are handed to ``send`` unchanged.
* **Accounting**: every scheduled request ends in exactly one outcome -
  ``completed``, an error kind, ``cancelled`` or ``missed`` - and
  ``all_accounted`` checks that the counters add up to ``scheduled``.
* **Overload**: when all client slots and the queue are full, the arrival is
  ``missed``. Missed arrivals, queue waits and a late dispatcher make the run
  ``generator_saturated``; they are never counted as engine errors.
* **Faults**: ``FaultPlan`` injects HTTP 429/503, timeouts, cancellations,
  stalled streams and dropped connections deterministically from a seed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .load_scheduler import DEFAULT_SATURATION_LAG_S, Clock, MonotonicClock

TRACE_REPLAY_SCHEMA_VERSION = 1
DEFAULT_TOLERANCE_S = DEFAULT_SATURATION_LAG_S

FAULT_KINDS = ("http_429", "http_503", "timeout", "cancel", "stalled_stream", "dropped_connection")


class TraceError(ValueError):
    """A trace file is malformed; the message names the line."""


@dataclass(frozen=True)
class TraceEntry:
    index: int
    offset_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_id: str = ""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _optional_count(record: Mapping[str, Any], key: str, line_no: int) -> int | None:
    value = record.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TraceError(f"line {line_no}: {key} must be a non-negative integer")
    return value


def parse_entry(raw: bytes | str, index: int, line_no: int, previous_offset: float) -> TraceEntry:
    try:
        record = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise TraceError(f"line {line_no}: invalid JSON ({exc})") from exc
    if not isinstance(record, dict):
        raise TraceError(f"line {line_no}: expected a JSON object")
    offset: Any = record.get("offset_s")
    if not _is_number(offset) or offset < 0:
        raise TraceError(f"line {line_no}: offset_s must be a finite number >= 0")
    if offset < previous_offset:
        raise TraceError(f"line {line_no}: offset_s {offset} is earlier than the previous entry")
    request_id = record.get("id", str(index))
    if not isinstance(request_id, str):
        raise TraceError(f"line {line_no}: id must be a string")
    return TraceEntry(
        index=index,
        offset_s=float(offset),
        input_tokens=_optional_count(record, "input_tokens", line_no),
        output_tokens=_optional_count(record, "output_tokens", line_no),
        request_id=request_id,
    )


def iter_trace(path: str | Path) -> Iterator[TraceEntry]:
    """Yield the entries of a JSONL trace one by one (blank lines are skipped)."""
    previous = 0.0
    index = 0
    with open(path, "rb") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            entry = parse_entry(raw, index, line_no, previous)
            previous = entry.offset_s
            index += 1
            yield entry


def build_manifest(path: str | Path) -> dict[str, Any]:
    """Replay manifest (provenance) computed in one streaming pass over the file."""
    digest = hashlib.sha256()
    count = 0
    previous = 0.0
    totals = {"input_tokens": 0, "output_tokens": 0}
    sized = {"input_tokens": 0, "output_tokens": 0}
    with open(path, "rb") as handle:
        for line_no, raw in enumerate(handle, start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            entry = parse_entry(raw, count, line_no, previous)
            previous = entry.offset_s
            count += 1
            for key in totals:
                value = getattr(entry, key)
                if value is not None:
                    totals[key] += value
                    sized[key] += 1
    return {
        "schema_version": TRACE_REPLAY_SCHEMA_VERSION,
        "file": Path(path).name,
        "sha256": digest.hexdigest(),
        "entries": count,
        "duration_s": previous,
        "input_tokens_total": totals["input_tokens"],
        "output_tokens_total": totals["output_tokens"],
        "entries_with_input_tokens": sized["input_tokens"],
        "entries_with_output_tokens": sized["output_tokens"],
    }


# --------------------------------------------------------------------- faults


class InjectedFault(Exception):  # noqa: N818 - reads better as a domain term
    """Raised by an injected fault; ``kind`` is one of ``FAULT_KINDS``."""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


@dataclass(frozen=True)
class FaultPlan:
    """Per-request fault probabilities, drawn deterministically from ``seed``."""

    seed: int
    rates: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        total = 0.0
        for kind, rate in self.rates.items():
            if kind not in FAULT_KINDS:
                raise ValueError(f"unknown fault kind {kind!r}; expected one of {', '.join(FAULT_KINDS)}")
            if not _is_number(rate) or not 0.0 <= rate <= 1.0:
                raise ValueError(f"rate for {kind} must be between 0 and 1")
            total += rate
        if total > 1.0 + 1e-9:
            raise ValueError("the fault rates add up to more than 1")

    def fault_for(self, index: int) -> str | None:
        draw = random.Random(f"{self.seed}:{index}").random()  # noqa: S311 - reproducible, not cryptography
        edge = 0.0
        for kind in FAULT_KINDS:
            edge += self.rates.get(kind, 0.0)
            if draw < edge:
                return kind
        return None


SendFn = Callable[[TraceEntry], Awaitable[Any]]


def inject_faults(send: SendFn, plan: FaultPlan, clock: Clock, *, stall_s: float = 3600.0) -> SendFn:
    """Wrap ``send`` so selected requests fail as described by ``plan``.

    ``timeout`` and ``stalled_stream`` first hang for ``stall_s``, so the replay's
    ``request_timeout_s`` is what ends them; without one they end as that fault.
    """

    async def faulty(entry: TraceEntry) -> Any:
        kind = plan.fault_for(entry.index)
        if kind is None:
            return await send(entry)
        if kind in ("timeout", "stalled_stream"):
            await clock.sleep(stall_s)
        if kind == "dropped_connection":
            raise ConnectionResetError("injected: connection dropped")
        raise InjectedFault(kind)

    return faulty


def classify_error(exc: BaseException) -> str:
    """Stable error kind for the counters."""
    if isinstance(exc, InjectedFault):
        return exc.kind
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(exc, ConnectionError):
        return "dropped_connection"
    return "error"


# --------------------------------------------------------------------- replay


@dataclass(frozen=True)
class ReplayResult:
    """Outcome of one request, handed to ``on_result`` and then forgotten."""

    entry: TraceEntry
    outcome: str  # completed | cancelled | missed | <error kind>
    sent_at: float | None = None
    finished_at: float | None = None
    dispatch_lag_s: float = 0.0
    queue_wait_s: float = 0.0
    detail: str | None = None


@dataclass
class ReplayStats:
    """Constant-size counters; nothing here grows with the trace length."""

    scheduled: int = 0
    completed: int = 0
    cancelled: int = 0
    missed: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    max_dispatch_lag_s: float = 0.0
    max_queue_wait_s: float = 0.0
    queued_requests: int = 0
    peak_in_flight: int = 0
    peak_queue: int = 0
    duration_s: float = 0.0
    tolerance_s: float = DEFAULT_TOLERANCE_S
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def error_total(self) -> int:
        return sum(self.errors.values())

    @property
    def accounted(self) -> int:
        return self.completed + self.cancelled + self.missed + self.error_total

    def saturation_reasons(self) -> list[str]:
        reasons: list[str] = []
        if self.missed:
            reasons.append("arrivals_missed")
        if self.queued_requests:
            reasons.append("client_concurrency_limit")
        if self.max_dispatch_lag_s > self.tolerance_s:
            reasons.append("dispatcher_late")
        return reasons

    def summary(self) -> dict[str, Any]:
        reasons = self.saturation_reasons()
        return {
            "provenance": self.provenance,
            "scheduled": self.scheduled,
            "completed": self.completed,
            "cancelled": self.cancelled,
            "missed_arrivals": self.missed,
            "errors": dict(sorted(self.errors.items())),
            "error_total": self.error_total,
            "all_accounted": self.accounted == self.scheduled,
            "max_dispatch_lag_s": self.max_dispatch_lag_s,
            "max_queue_wait_s": self.max_queue_wait_s,
            "peak_in_flight": self.peak_in_flight,
            "peak_queue": self.peak_queue,
            "duration_s": self.duration_s,
            "tolerance_s": self.tolerance_s,
            "within_tolerance": self.max_dispatch_lag_s <= self.tolerance_s,
            "generator_saturated": bool(reasons),
            "saturation_reasons": reasons,
        }


def _check_limits(max_concurrency: Any, max_queue: Any, tolerance_s: Any, request_timeout_s: Any) -> None:
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
        raise ValueError("max_concurrency must be an integer >= 1")
    if isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue < 0:
        raise ValueError("max_queue must be an integer >= 0")
    if not _is_number(tolerance_s) or tolerance_s < 0:
        raise ValueError("tolerance_s must be a number >= 0")
    if request_timeout_s is not None and (not _is_number(request_timeout_s) or request_timeout_s <= 0):
        raise ValueError("request_timeout_s must be a number > 0")


async def replay(
    entries: Iterable[TraceEntry],
    send: SendFn,
    *,
    clock: Clock | None = None,
    max_concurrency: int,
    max_queue: int = 0,
    request_timeout_s: float | None = None,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
    stop: asyncio.Event | None = None,
    on_result: Callable[[ReplayResult], None] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> ReplayStats:
    """Replay ``entries`` against ``send``; set ``stop`` to cancel the rest of the run."""
    _check_limits(max_concurrency, max_queue, tolerance_s, request_timeout_s)
    clock = clock or MonotonicClock()
    stats = ReplayStats(tolerance_s=float(tolerance_s), provenance=dict(provenance or {}))
    stats.provenance.setdefault("replay_schema_version", TRACE_REPLAY_SCHEMA_VERSION)
    stats.provenance.update(
        {"max_concurrency": max_concurrency, "max_queue": max_queue, "request_timeout_s": request_timeout_s}
    )
    start = clock.now()
    queue: deque[tuple[TraceEntry, float, float]] = deque()  # entry, ready_at, dispatch_lag
    tasks: set[asyncio.Task[None]] = set()

    def emit(result: ReplayResult) -> None:
        if result.outcome == "completed":
            stats.completed += 1
        elif result.outcome == "cancelled":
            stats.cancelled += 1
        elif result.outcome == "missed":
            stats.missed += 1
        else:
            stats.errors[result.outcome] = stats.errors.get(result.outcome, 0) + 1
        if on_result is not None:
            on_result(result)

    async def run_one(entry: TraceEntry, ready_at: float, lag: float) -> None:
        sent_at = clock.now() - start
        wait = max(0.0, sent_at - ready_at)
        stats.max_queue_wait_s = max(stats.max_queue_wait_s, wait)
        if wait > 0:
            stats.queued_requests += 1
        outcome, detail = "completed", None
        work = asyncio.ensure_future(send(entry))
        sleeper = asyncio.ensure_future(clock.sleep(request_timeout_s)) if request_timeout_s else None
        try:
            await asyncio.wait({work, *([sleeper] if sleeper else [])}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                work.cancel()
                outcome = "timeout"
            else:
                exc = None if work.cancelled() else work.exception()
                if work.cancelled():
                    outcome = "cancelled"
                elif exc is not None:
                    outcome = "cancelled" if classify_error(exc) == "cancel" else classify_error(exc)
                    detail = f"{type(exc).__name__}: {exc}"
        except asyncio.CancelledError:
            work.cancel()
            outcome = "cancelled"
        finally:
            if sleeper is not None:
                sleeper.cancel()
        emit(ReplayResult(entry, outcome, sent_at, clock.now() - start, lag, wait, detail))

    def launch(entry: TraceEntry, ready_at: float, lag: float) -> None:
        task = asyncio.ensure_future(run_one(entry, ready_at, lag))
        tasks.add(task)
        stats.peak_in_flight = max(stats.peak_in_flight, len(tasks))
        task.add_done_callback(finished)

    def finished(task: asyncio.Task[None]) -> None:
        tasks.discard(task)
        while queue and len(tasks) < max_concurrency:
            launch(*queue.popleft())

    async def cancel_everything() -> None:
        for entry, _ready, lag in queue:
            emit(ReplayResult(entry, "cancelled", dispatch_lag_s=lag))
        queue.clear()
        pending = list(tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    stop_wait = asyncio.ensure_future(stop.wait()) if stop is not None else None

    def stopping() -> bool:
        return stop is not None and stop.is_set()

    async def pause(seconds: float) -> None:
        """Sleep, but wake up early when ``stop`` is set."""
        if stop_wait is None:
            await clock.sleep(seconds)
            return
        sleeper = asyncio.ensure_future(clock.sleep(seconds))
        try:
            await asyncio.wait({sleeper, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            sleeper.cancel()

    try:
        for entry in entries:
            stats.scheduled += 1
            if stopping():
                emit(ReplayResult(entry, "cancelled"))
                continue
            await pause(start + entry.offset_s - clock.now())
            if stopping():
                await cancel_everything()
                emit(ReplayResult(entry, "cancelled"))
                continue
            ready = clock.now() - start
            lag = max(0.0, ready - entry.offset_s)
            stats.max_dispatch_lag_s = max(stats.max_dispatch_lag_s, lag)
            if len(tasks) < max_concurrency and not queue:
                launch(entry, ready, lag)
            elif len(queue) < max_queue:
                queue.append((entry, ready, lag))
                stats.peak_queue = max(stats.peak_queue, len(queue))
            else:
                emit(ReplayResult(entry, "missed", dispatch_lag_s=lag))
        while tasks or queue:
            if stopping():
                await cancel_everything()
                break
            await asyncio.wait({*tasks, *([stop_wait] if stop_wait else [])}, return_when=asyncio.FIRST_COMPLETED)
            await asyncio.sleep(0)
    finally:
        if stop_wait is not None:
            stop_wait.cancel()
    stats.duration_s = clock.now() - start
    return stats
