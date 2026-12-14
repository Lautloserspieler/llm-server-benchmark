"""Deterministic load scheduler: closed-loop, constant-rate and seeded Poisson.

Pure scheduling logic on an injectable clock; no network, no GPU. The caller
supplies ``send(index, scheduled_at)`` (an ``async`` callable), so the same code
runs against a real server, a fake server or a virtual clock in tests.

Modes (``LOAD_SCHEDULER_SCHEMA_VERSION`` 1):

* ``closed_loop``: ``concurrency`` workers, each sends its next request as soon
  as the previous one finished. There is no arrival schedule.
* ``constant_rate``: arrival ``i`` is scheduled at ``i / rate_rps`` seconds.
* ``poisson``: exponential inter-arrival times with mean ``1 / rate_rps`` drawn
  from ``random.Random(seed)``. The seed is mandatory and recorded in the
  provenance, so the same plan always produces the same offsets.

Open-loop modes never slow the arrival clock down. When ``max_concurrency``
requests are in flight a late arrival waits in a queue of ``max_queue`` slots;
if that is full too, the arrival is reported as *missed*, never silently
dropped or delayed. Two client-side effects are measured separately from engine
behaviour and flagged as generator saturation, not as engine failure:

* ``queue_wait_s``: the request had to wait for a free client slot.
* ``dispatch_lag_s``: the dispatcher woke up later than scheduled.

Timestamps use the same field names as ``request_metrics.RequestTrace``
(``scheduled_at``, ``sent_at``, ``completed_at``, ``error_at``); see
``to_request_trace``.
"""
from __future__ import annotations

import asyncio
import heapq
import math
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from .request_metrics import RequestTrace

LOAD_SCHEDULER_SCHEMA_VERSION = 1

_T = TypeVar("_T")

MODES = ("closed_loop", "constant_rate", "poisson")
DEFAULT_SATURATION_LAG_S = 0.05

SendFn = Callable[[int, float | None], Awaitable[Any]]


class Clock(Protocol):
    """Monotonic clock in seconds plus an awaitable sleep."""

    def now(self) -> float:
        """Current time in seconds on a monotonic scale."""
        raise NotImplementedError

    async def sleep(self, seconds: float) -> None:
        """Suspend for ``seconds`` of this clock's time."""
        raise NotImplementedError


class MonotonicClock:
    """Real clock based on ``time.monotonic`` and ``asyncio.sleep``."""

    def now(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(max(0.0, seconds))


class VirtualClock:
    """Deterministic clock for tests; time only advances through ``run_virtual``."""

    def __init__(self) -> None:
        self._now = 0.0
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._seq = 0

    def now(self) -> float:
        return self._now

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._seq += 1
        heapq.heappush(self._waiters, (self._now + seconds, self._seq, future))
        await future

    async def _advance(self) -> bool:
        """Wake the earliest sleeper. Returns ``False`` when nobody sleeps."""
        while self._waiters:
            when, _seq, future = heapq.heappop(self._waiters)
            if future.cancelled():
                continue
            self._now = max(self._now, when)
            future.set_result(None)
            return True
        return False


async def _drive(clock: VirtualClock, main: asyncio.Task[Any]) -> None:
    while not main.done():
        for _ in range(200):  # let every ready task run until all of them are waiting
            await asyncio.sleep(0)
            if main.done():
                return
        if not await clock._advance():  # noqa: SLF001
            raise RuntimeError("virtual clock deadlock: no task is sleeping and the run is not finished")


def run_virtual(clock: VirtualClock, coro: Coroutine[Any, Any, _T]) -> _T:
    """Run ``coro`` to completion, advancing ``clock`` whenever everything sleeps."""

    async def _main() -> _T:
        task = asyncio.ensure_future(coro)
        driver = asyncio.ensure_future(_drive(clock, task))
        try:
            await asyncio.wait({task, driver}, return_when=asyncio.FIRST_COMPLETED)
            if not task.done():  # the driver gave up: nothing is sleeping and the run is stuck
                task.cancel()
                driver.result()
            return task.result()
        finally:
            driver.cancel()

    return asyncio.run(_main())


@dataclass(frozen=True)
class ArrivalPlan:
    """Immutable description of one load run, including its provenance."""

    mode: str
    requests: int
    rate_rps: float | None = None
    concurrency: int | None = None
    seed: int | None = None
    offsets: tuple[float, ...] = ()

    def provenance(self) -> dict[str, Any]:
        return {
            "schema_version": LOAD_SCHEDULER_SCHEMA_VERSION,
            "mode": self.mode,
            "requests": self.requests,
            "rate_rps": self.rate_rps,
            "concurrency": self.concurrency,
            "seed": self.seed,
        }


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _positive_rate(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("rate_rps must be a finite number > 0")
    return float(value)


def build_plan(
    mode: str,
    requests: int,
    *,
    rate_rps: float | None = None,
    concurrency: int | None = None,
    seed: int | None = None,
) -> ArrivalPlan:
    """Validate the parameters and precompute the arrival offsets."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {', '.join(MODES)}")
    count = _positive_int("requests", requests)
    if mode == "closed_loop":
        if rate_rps is not None:
            raise ValueError("closed_loop has no arrival rate; use concurrency")
        return ArrivalPlan(mode, count, concurrency=_positive_int("concurrency", concurrency), seed=seed)
    if rate_rps is None:
        raise ValueError(f"{mode} needs rate_rps")
    rate = _positive_rate(rate_rps)
    if mode == "constant_rate":
        return ArrivalPlan(mode, count, rate_rps=rate, seed=seed, offsets=tuple(i / rate for i in range(count)))
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("poisson needs an integer seed for reproducible arrivals")
    rng = random.Random(seed)  # noqa: S311 - reproducible schedule, not cryptography
    offsets: list[float] = []
    current = 0.0
    for _ in range(count):
        offsets.append(current)
        current += rng.expovariate(rate)
    return ArrivalPlan(mode, count, rate_rps=rate, seed=seed, offsets=tuple(offsets))


@dataclass
class Arrival:
    """Outcome of one scheduled request; times are relative to the run start."""

    index: int
    scheduled_at: float | None
    status: str = "pending"  # completed | error | missed
    sent_at: float | None = None
    completed_at: float | None = None
    error_at: float | None = None
    dispatch_lag_s: float = 0.0
    queue_wait_s: float = 0.0
    error: str | None = None
    result: Any = field(default=None, repr=False)


@dataclass
class ScheduleResult:
    plan: ArrivalPlan
    arrivals: list[Arrival]
    duration_s: float
    max_concurrency: int
    max_queue: int
    saturation_lag_s: float

    @property
    def missed(self) -> int:
        return sum(1 for a in self.arrivals if a.status == "missed")

    @property
    def max_dispatch_lag_s(self) -> float:
        return max((a.dispatch_lag_s for a in self.arrivals), default=0.0)

    @property
    def max_queue_wait_s(self) -> float:
        return max((a.queue_wait_s for a in self.arrivals), default=0.0)

    def saturation_reasons(self) -> list[str]:
        reasons: list[str] = []
        if self.missed:
            reasons.append("arrivals_missed")
        if any(a.queue_wait_s > 0 for a in self.arrivals):
            reasons.append("client_concurrency_limit")
        if self.max_dispatch_lag_s > self.saturation_lag_s:
            reasons.append("dispatcher_late")
        return reasons

    def summary(self) -> dict[str, Any]:
        reasons = self.saturation_reasons()
        return {
            "provenance": self.plan.provenance(),
            "requests": len(self.arrivals),
            "completed": sum(1 for a in self.arrivals if a.status == "completed"),
            "errors": sum(1 for a in self.arrivals if a.status == "error"),
            "missed_arrivals": self.missed,
            "max_dispatch_lag_s": self.max_dispatch_lag_s,
            "max_queue_wait_s": self.max_queue_wait_s,
            "duration_s": self.duration_s,
            "generator_saturated": bool(reasons),
            "saturation_reasons": reasons,
        }


def to_request_trace(arrival: Arrival, *, start: float = 0.0, warmup: bool = False) -> RequestTrace:
    """Convert to the ``RequestTrace`` of ``request_metrics`` (``start`` shifts to absolute time)."""

    def shift(value: float | None) -> float | None:
        return None if value is None else value + start

    return RequestTrace(
        request_id=str(arrival.index),
        scheduled_at=shift(arrival.scheduled_at),
        sent_at=shift(arrival.sent_at),
        completed_at=shift(arrival.completed_at),
        error_at=shift(arrival.error_at),
        success=arrival.status == "completed",
        warmup=warmup,
    )


async def _execute(arrival: Arrival, send: SendFn, clock: Clock, start: float) -> None:
    arrival.sent_at = clock.now() - start
    try:
        arrival.result = await send(arrival.index, arrival.scheduled_at)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - a failing request is a result, not a crash
        arrival.status = "error"
        arrival.error = f"{type(exc).__name__}: {exc}"
        arrival.error_at = clock.now() - start
    else:
        arrival.status = "completed"
        arrival.completed_at = clock.now() - start


async def run_plan(
    plan: ArrivalPlan,
    send: SendFn,
    *,
    clock: Clock | None = None,
    max_concurrency: int | None = None,
    max_queue: int = 0,
    saturation_lag_s: float = DEFAULT_SATURATION_LAG_S,
) -> ScheduleResult:
    """Execute ``plan``. ``max_concurrency`` bounds in-flight requests in open-loop modes."""
    clock = clock or MonotonicClock()
    if isinstance(max_queue, bool) or not isinstance(max_queue, int) or max_queue < 0:
        raise ValueError("max_queue must be an integer >= 0")
    start = clock.now()
    if plan.mode == "closed_loop":
        arrivals = await _run_closed_loop(plan, send, clock, start)
        limit = plan.concurrency or 1
    else:
        limit = _positive_int("max_concurrency", max_concurrency)
        arrivals = await _run_open_loop(plan, send, clock, start, limit, max_queue)
    return ScheduleResult(plan, arrivals, clock.now() - start, limit, max_queue, saturation_lag_s)


async def _run_closed_loop(plan: ArrivalPlan, send: SendFn, clock: Clock, start: float) -> list[Arrival]:
    arrivals = [Arrival(index=i, scheduled_at=None) for i in range(plan.requests)]
    cursor = 0

    async def worker() -> None:
        nonlocal cursor
        while cursor < len(arrivals):
            arrival = arrivals[cursor]
            cursor += 1
            await _execute(arrival, send, clock, start)

    await asyncio.gather(*(worker() for _ in range(plan.concurrency or 1)))
    return arrivals


async def _run_open_loop(
    plan: ArrivalPlan, send: SendFn, clock: Clock, start: float, limit: int, max_queue: int
) -> list[Arrival]:
    arrivals = [Arrival(index=i, scheduled_at=offset) for i, offset in enumerate(plan.offsets)]
    queue: deque[Arrival] = deque()
    tasks: set[asyncio.Task[None]] = set()
    in_flight = 0

    def launch(arrival: Arrival, ready_at: float) -> None:
        nonlocal in_flight
        in_flight += 1
        arrival.queue_wait_s = max(0.0, (clock.now() - start) - ready_at)
        task = asyncio.ensure_future(_execute(arrival, send, clock, start))
        tasks.add(task)
        task.add_done_callback(lambda t: finished(t))

    ready_times: dict[int, float] = {}

    def finished(task: asyncio.Task[None]) -> None:
        nonlocal in_flight
        tasks.discard(task)
        in_flight -= 1
        while queue and in_flight < limit:
            waiting = queue.popleft()
            launch(waiting, ready_times[waiting.index])

    for arrival in arrivals:
        assert arrival.scheduled_at is not None
        await clock.sleep(start + arrival.scheduled_at - clock.now())
        arrival.dispatch_lag_s = max(0.0, (clock.now() - start) - arrival.scheduled_at)
        ready = clock.now() - start
        ready_times[arrival.index] = ready
        if in_flight < limit and not queue:
            launch(arrival, ready)
        elif len(queue) < max_queue:
            queue.append(arrival)
        else:
            arrival.status = "missed"
    while tasks or queue:
        if tasks:
            await asyncio.wait(set(tasks))
        await asyncio.sleep(0)
    return arrivals
