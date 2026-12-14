import asyncio

import pytest

from llmbench import load_scheduler as ls
from llmbench.request_metrics import request_metrics


def _run(plan, service_s=0.0, **kwargs):
    clock = ls.VirtualClock()

    async def send(index, _scheduled):
        delay = service_s(index) if callable(service_s) else service_s
        await clock.sleep(delay)
        return index

    return ls.run_virtual(clock, ls.run_plan(plan, send, clock=clock, **kwargs))


# ------------------------------------------------------------------ plans


def test_constant_rate_offsets_are_exact():
    plan = ls.build_plan("constant_rate", 5, rate_rps=4)
    assert plan.offsets == (0.0, 0.25, 0.5, 0.75, 1.0)


def test_poisson_is_reproducible_and_seed_dependent():
    a = ls.build_plan("poisson", 50, rate_rps=10, seed=7)
    b = ls.build_plan("poisson", 50, rate_rps=10, seed=7)
    c = ls.build_plan("poisson", 50, rate_rps=10, seed=8)
    assert a.offsets == b.offsets != c.offsets
    assert a.offsets[0] == 0.0
    assert all(x < y for x, y in zip(a.offsets, a.offsets[1:], strict=False))


def test_poisson_known_fixture():
    plan = ls.build_plan("poisson", 4, rate_rps=2.0, seed=1)
    assert plan.offsets == pytest.approx((0.0, 0.07214553, 1.01222366, 1.73370813), abs=1e-6)
    # mean inter-arrival converges to 1 / rate
    long = ls.build_plan("poisson", 20000, rate_rps=5.0, seed=3).offsets
    assert long[-1] / (len(long) - 1) == pytest.approx(0.2, rel=0.03)


def test_provenance_records_seed_and_parameters():
    prov = ls.build_plan("poisson", 3, rate_rps=2, seed=42).provenance()
    assert prov == {
        "schema_version": 1,
        "mode": "poisson",
        "requests": 3,
        "rate_rps": 2.0,
        "concurrency": None,
        "seed": 42,
    }


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        (("nope", 1), {}),
        (("constant_rate", 0), {"rate_rps": 1}),
        (("constant_rate", True), {"rate_rps": 1}),
        (("constant_rate", 1), {}),
        (("constant_rate", 1), {"rate_rps": 0}),
        (("constant_rate", 1), {"rate_rps": float("inf")}),
        (("constant_rate", 1), {"rate_rps": True}),
        (("poisson", 1), {"rate_rps": 1}),
        (("poisson", 1), {"rate_rps": 1, "seed": True}),
        (("closed_loop", 1), {}),
        (("closed_loop", 1), {"concurrency": 0}),
        (("closed_loop", 1), {"concurrency": 1, "rate_rps": 1}),
    ],
)
def test_invalid_plans_are_rejected(args, kwargs):
    with pytest.raises(ValueError):
        ls.build_plan(*args, **kwargs)


# ------------------------------------------------------------ closed loop


def test_closed_loop_keeps_concurrency_and_runs_all_requests():
    plan = ls.build_plan("closed_loop", 6, concurrency=2)
    result = _run(plan, service_s=1.0)
    assert [a.status for a in result.arrivals] == ["completed"] * 6
    assert result.duration_s == pytest.approx(3.0)
    assert [a.sent_at for a in result.arrivals] == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]
    assert result.summary()["generator_saturated"] is False
    assert all(a.scheduled_at is None for a in result.arrivals)


# --------------------------------------------------------------- open loop


def test_constant_rate_sends_on_schedule_when_engine_is_fast():
    plan = ls.build_plan("constant_rate", 4, rate_rps=2)
    result = _run(plan, service_s=0.1, max_concurrency=8)
    assert [a.sent_at for a in result.arrivals] == [0.0, 0.5, 1.0, 1.5]
    summary = result.summary()
    assert summary["completed"] == 4 and summary["missed_arrivals"] == 0
    assert summary["generator_saturated"] is False and summary["saturation_reasons"] == []


def test_slow_engine_with_enough_slots_is_not_generator_saturation():
    plan = ls.build_plan("constant_rate", 4, rate_rps=2)
    result = _run(plan, service_s=3.0, max_concurrency=8)
    assert result.summary()["generator_saturated"] is False
    assert all(a.queue_wait_s == 0 for a in result.arrivals)


def test_client_limit_queues_requests_and_is_flagged():
    plan = ls.build_plan("constant_rate", 4, rate_rps=10)
    result = _run(plan, service_s=1.0, max_concurrency=1, max_queue=10)
    assert [a.status for a in result.arrivals] == ["completed"] * 4
    assert [a.sent_at for a in result.arrivals] == [0.0, 1.0, 2.0, 3.0]
    assert [round(a.queue_wait_s, 3) for a in result.arrivals] == [0.0, 0.9, 1.8, 2.7]
    summary = result.summary()
    assert summary["generator_saturated"] is True
    assert summary["saturation_reasons"] == ["client_concurrency_limit"]
    assert summary["missed_arrivals"] == 0


def test_full_queue_reports_missed_arrivals():
    plan = ls.build_plan("constant_rate", 5, rate_rps=10)
    result = _run(plan, service_s=1.0, max_concurrency=1, max_queue=1)
    statuses = [a.status for a in result.arrivals]
    assert statuses.count("missed") == 3 and statuses.count("completed") == 2
    missed = [a for a in result.arrivals if a.status == "missed"]
    assert all(a.sent_at is None and a.completed_at is None for a in missed)
    summary = result.summary()
    assert summary["missed_arrivals"] == 3
    assert "arrivals_missed" in summary["saturation_reasons"]


def test_errors_are_results_and_do_not_count_as_saturation():
    plan = ls.build_plan("constant_rate", 3, rate_rps=1)
    clock = ls.VirtualClock()

    async def send(index, _scheduled):
        await clock.sleep(0.1)
        if index == 1:
            raise RuntimeError("HTTP 500")
        return index

    result = ls.run_virtual(clock, ls.run_plan(plan, send, clock=clock, max_concurrency=4))
    assert [a.status for a in result.arrivals] == ["completed", "error", "completed"]
    bad = result.arrivals[1]
    assert bad.error == "RuntimeError: HTTP 500" and bad.error_at == pytest.approx(1.1)
    assert result.summary()["errors"] == 1 and result.summary()["generator_saturated"] is False


def test_late_dispatcher_is_flagged():
    class LateClock(ls.VirtualClock):
        async def sleep(self, seconds):
            await super().sleep(seconds + (0.2 if seconds > 0 else 0))

    clock = LateClock()

    async def send(_i, _s):
        return None

    plan = ls.build_plan("constant_rate", 3, rate_rps=1)
    result = ls.run_virtual(clock, ls.run_plan(plan, send, clock=clock, max_concurrency=2))
    assert result.max_dispatch_lag_s == pytest.approx(0.2)
    assert result.saturation_reasons() == ["dispatcher_late"]
    result.saturation_lag_s = 0.5
    assert result.saturation_reasons() == []


def test_same_seed_gives_identical_run():
    plan = ls.build_plan("poisson", 30, rate_rps=20, seed=5)
    first = _run(plan, service_s=lambda i: 0.01 * (i % 5), max_concurrency=4, max_queue=100)
    second = _run(plan, service_s=lambda i: 0.01 * (i % 5), max_concurrency=4, max_queue=100)
    assert [(a.sent_at, a.completed_at) for a in first.arrivals] == [
        (a.sent_at, a.completed_at) for a in second.arrivals
    ]


def test_invalid_run_parameters():
    plan = ls.build_plan("constant_rate", 1, rate_rps=1)
    with pytest.raises(ValueError, match="max_concurrency"):
        _run(plan)
    with pytest.raises(ValueError, match="max_queue"):
        _run(plan, max_concurrency=1, max_queue=-1)


# ------------------------------------------------------------ integration


def test_arrivals_feed_request_metrics():
    plan = ls.build_plan("constant_rate", 2, rate_rps=1)
    result = _run(plan, service_s=0.5, max_concurrency=2)
    trace = ls.to_request_trace(result.arrivals[1], start=100.0, warmup=True)
    assert trace.request_id == "1" and trace.scheduled_at == 101.0 and trace.sent_at == 101.0
    assert trace.completed_at == pytest.approx(101.5) and trace.success and trace.warmup
    assert request_metrics(trace)["e2e_s"] == pytest.approx(0.5)
    failed = ls.Arrival(index=2, scheduled_at=None, status="error", sent_at=1.0, error_at=2.0)
    assert ls.to_request_trace(failed).success is False


# ------------------------------------------------------------------ clocks


def test_real_clock_runs_a_tiny_plan():
    plan = ls.build_plan("constant_rate", 2, rate_rps=200)

    async def send(index, _s):
        return index

    result = asyncio.run(ls.run_plan(plan, send, max_concurrency=2))
    assert [a.status for a in result.arrivals] == ["completed", "completed"]
    assert ls.MonotonicClock().now() > 0


def test_virtual_clock_deadlock_is_reported():
    clock = ls.VirtualClock()

    async def stuck():
        await asyncio.get_running_loop().create_future()

    with pytest.raises(RuntimeError, match="deadlock"):
        ls.run_virtual(clock, stuck())


def test_virtual_clock_ignores_cancelled_sleepers():
    clock = ls.VirtualClock()

    async def main():
        task = asyncio.ensure_future(clock.sleep(5))
        await asyncio.sleep(0)
        task.cancel()
        await clock.sleep(1)
        await clock.sleep(0)
        return clock.now()

    assert ls.run_virtual(clock, main()) == 1.0
