import asyncio
import inspect
import json
import tracemalloc

import pytest

from llmbench import trace_replay as tr
from llmbench.load_scheduler import VirtualClock, run_virtual


def _entries(offsets, **kw):
    return [tr.TraceEntry(index=i, offset_s=o, request_id=str(i), **kw) for i, o in enumerate(offsets)]


def _replay(entries, send=None, service_s=0.0, **kwargs):
    clock = VirtualClock()
    kwargs.setdefault("max_concurrency", 8)

    async def default_send(entry):
        await clock.sleep(service_s)
        return entry.index

    return run_virtual(clock, tr.replay(entries, send or default_send, clock=clock, **kwargs)), clock


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- trace files


def test_iter_trace_reads_entries_lazily_and_skips_blank_lines(tmp_path):
    path = _write(
        tmp_path / "t.jsonl",
        [
            '{"offset_s": 0, "input_tokens": 10, "output_tokens": 5, "id": "a"}',
            "",
            '{"offset_s": 1.5}',
        ],
    )
    entries = list(tr.iter_trace(path))
    assert entries == [
        tr.TraceEntry(0, 0.0, 10, 5, "a"),
        tr.TraceEntry(1, 1.5, None, None, "1"),
    ]
    assert inspect.isgenerator(tr.iter_trace(path))


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", "line 1: invalid JSON"),
        ("[1]", "expected a JSON object"),
        ('{"input_tokens": 1}', "offset_s must be"),
        ('{"offset_s": -1}', "offset_s must be"),
        ('{"offset_s": true}', "offset_s must be"),
        ('{"offset_s": 1, "input_tokens": -3}', "input_tokens must be"),
        ('{"offset_s": 1, "output_tokens": 1.5}', "output_tokens must be"),
        ('{"offset_s": 1, "id": 7}', "id must be a string"),
    ],
)
def test_invalid_trace_lines_name_the_line(tmp_path, line, message):
    path = _write(tmp_path / "t.jsonl", [line])
    with pytest.raises(tr.TraceError, match=message):
        list(tr.iter_trace(path))
    with pytest.raises(tr.TraceError, match=message):
        tr.build_manifest(path)


def test_trace_must_be_ordered(tmp_path):
    path = _write(tmp_path / "t.jsonl", ['{"offset_s": 2}', '{"offset_s": 1}'])
    with pytest.raises(tr.TraceError, match="line 2: offset_s 1 is earlier"):
        list(tr.iter_trace(path))


def test_manifest_records_hash_counts_and_sizes(tmp_path):
    path = _write(
        tmp_path / "t.jsonl",
        ['{"offset_s": 0, "input_tokens": 10, "output_tokens": 4}', "", '{"offset_s": 2, "input_tokens": 6}'],
    )
    manifest = tr.build_manifest(path)
    assert manifest["file"] == "t.jsonl" and manifest["entries"] == 2 and manifest["duration_s"] == 2.0
    assert manifest["input_tokens_total"] == 16 and manifest["output_tokens_total"] == 4
    assert manifest["entries_with_input_tokens"] == 2 and manifest["entries_with_output_tokens"] == 1
    assert len(manifest["sha256"]) == 64 and manifest["schema_version"] == 1
    assert tr.build_manifest(path) == manifest
    path.write_bytes(path.read_bytes() + b"\n")
    assert tr.build_manifest(path)["sha256"] != manifest["sha256"]


# ------------------------------------------------------------ time and order


def test_replay_respects_stored_times_order_and_size():
    seen = []

    async def send(entry):
        seen.append((entry.index, entry.input_tokens, entry.output_tokens))

    entries = _entries([0.0, 0.5, 0.5, 2.0], input_tokens=100, output_tokens=20)
    stats, clock = _replay(entries, send=send)
    assert seen == [(0, 100, 20), (1, 100, 20), (2, 100, 20), (3, 100, 20)]
    assert stats.completed == 4 and stats.scheduled == 4
    assert stats.max_dispatch_lag_s == 0.0 and clock.now() == 2.0
    summary = stats.summary()
    assert summary["within_tolerance"] and summary["all_accounted"] and not summary["generator_saturated"]


def test_results_report_sent_times():
    results = []
    _replay(_entries([0.0, 1.0, 3.0]), service_s=0.25, on_result=results.append)
    assert [r.sent_at for r in results] == [0.0, 1.0, 3.0]
    assert [r.finished_at for r in results] == [0.25, 1.25, 3.25]
    assert all(r.outcome == "completed" and r.detail is None for r in results)


def test_late_dispatcher_breaks_tolerance_and_is_flagged():
    class LateClock(VirtualClock):
        async def sleep(self, seconds):
            await super().sleep(seconds + (0.2 if seconds > 0 else 0))

    clock = LateClock()

    async def send(_entry):
        return None

    stats = run_virtual(clock, tr.replay(_entries([0.0, 1.0]), send, clock=clock, max_concurrency=2))
    summary = stats.summary()
    assert summary["max_dispatch_lag_s"] == pytest.approx(0.2) and summary["within_tolerance"] is False
    assert summary["saturation_reasons"] == ["dispatcher_late"]
    clock2 = LateClock()
    relaxed = run_virtual(
        clock2, tr.replay(_entries([0.0, 1.0]), send, clock=clock2, max_concurrency=2, tolerance_s=0.5)
    )
    assert relaxed.summary()["within_tolerance"] is True


# ----------------------------------------------------------------- overload


def test_overload_is_missed_arrivals_not_engine_errors():
    results = []
    stats, _ = _replay(_entries([0.0] * 6), service_s=1.0, max_concurrency=1, max_queue=1, on_result=results.append)
    assert stats.completed == 2 and stats.missed == 4 and stats.error_total == 0
    summary = stats.summary()
    assert summary["all_accounted"] and summary["generator_saturated"]
    assert set(summary["saturation_reasons"]) == {"arrivals_missed", "client_concurrency_limit"}
    assert summary["peak_in_flight"] == 1 and summary["peak_queue"] == 1
    assert sum(r.outcome == "missed" for r in results) == 4


def test_queue_wait_is_client_side_saturation():
    stats, _ = _replay(_entries([0.0, 0.0, 0.0]), service_s=1.0, max_concurrency=1, max_queue=5)
    assert stats.completed == 3 and stats.max_queue_wait_s == pytest.approx(2.0)
    assert stats.saturation_reasons() == ["client_concurrency_limit"]


# --------------------------------------------------------------- fault paths


def test_fault_plan_is_deterministic_and_validated():
    plan = tr.FaultPlan(seed=3, rates={"http_429": 0.3, "http_503": 0.3})
    first = [plan.fault_for(i) for i in range(200)]
    assert first == [tr.FaultPlan(seed=3, rates=plan.rates).fault_for(i) for i in range(200)]
    assert first != [tr.FaultPlan(seed=4, rates=plan.rates).fault_for(i) for i in range(200)]
    assert set(first) == {"http_429", "http_503", None}
    assert 0.2 < first.count("http_429") / 200 < 0.4
    assert all(tr.FaultPlan(seed=1).fault_for(i) is None for i in range(20))
    for bad in (
        lambda: tr.FaultPlan(seed=True),
        lambda: tr.FaultPlan(seed=1, rates={"nope": 0.1}),
        lambda: tr.FaultPlan(seed=1, rates={"http_429": 1.5}),
        lambda: tr.FaultPlan(seed=1, rates={"http_429": 0.7, "http_503": 0.7}),
    ):
        with pytest.raises(ValueError):
            bad()


def test_every_fault_kind_is_accounted_for():
    clock = VirtualClock()

    async def base(_entry):
        await clock.sleep(0.1)

    results = []
    for kind in tr.FAULT_KINDS:
        plan = tr.FaultPlan(seed=1, rates={kind: 1.0})
        send = tr.inject_faults(base, plan, clock, stall_s=100.0)
        stats = run_virtual(
            clock,
            tr.replay(
                _entries([0.0, 1.0]),
                send,
                clock=clock,
                max_concurrency=2,
                request_timeout_s=5.0,
                on_result=results.append,
            ),
        )
        summary = stats.summary()
        assert summary["scheduled"] == 2 and summary["all_accounted"], kind
        if kind == "cancel":
            assert stats.cancelled == 2 and stats.errors == {}
        else:
            expected = {"stalled_stream": "timeout"}.get(kind, kind)
            assert stats.errors == {expected: 2}, kind
        assert not summary["generator_saturated"], kind


def test_stalled_request_is_cut_by_timeout_and_frees_its_slot():
    clock = VirtualClock()
    plan = tr.FaultPlan(seed=1, rates={"stalled_stream": 1.0})

    async def base(_entry):
        return None

    send = tr.inject_faults(base, plan, clock, stall_s=1000.0)
    stats = run_virtual(
        clock,
        tr.replay(_entries([0.0, 0.0, 0.0]), send, clock=clock, max_concurrency=1, max_queue=5, request_timeout_s=2.0),
    )
    assert stats.errors == {"timeout": 3} and stats.duration_s == pytest.approx(6.0)


def test_stall_without_timeout_ends_as_that_fault():
    clock = VirtualClock()
    plan = tr.FaultPlan(seed=1, rates={"timeout": 1.0})

    async def base(_entry):
        return None

    send = tr.inject_faults(base, plan, clock, stall_s=3.0)
    stats = run_virtual(clock, tr.replay(_entries([0.0]), send, clock=clock, max_concurrency=1))
    assert stats.errors == {"timeout": 1} and stats.duration_s == 3.0


def test_mixed_faults_leave_healthy_requests_completed():
    clock = VirtualClock()
    plan = tr.FaultPlan(seed=9, rates={"http_503": 0.2, "dropped_connection": 0.1})

    async def base(_entry):
        await clock.sleep(0.01)

    send = tr.inject_faults(base, plan, clock)
    stats = run_virtual(
        clock, tr.replay(_entries([i * 0.01 for i in range(300)]), send, clock=clock, max_concurrency=8)
    )
    summary = stats.summary()
    assert summary["all_accounted"] and summary["completed"] > 150
    assert set(summary["errors"]) == {"http_503", "dropped_connection"}
    assert summary["completed"] + summary["error_total"] == 300


def test_classify_error():
    assert tr.classify_error(tr.InjectedFault("http_429")) == "http_429"
    assert tr.classify_error(TimeoutError()) == "timeout"
    assert tr.classify_error(ConnectionResetError()) == "dropped_connection"
    assert tr.classify_error(ValueError("x")) == "error"


def test_unexpected_exception_is_an_error_result_with_detail():
    results = []

    async def send(_entry):
        raise RuntimeError("boom")

    stats, _ = _replay(_entries([0.0]), send=send, on_result=results.append)
    assert stats.errors == {"error": 1} and results[0].detail == "RuntimeError: boom"


# ------------------------------------------------------------- cancellation


def test_stop_cancels_in_flight_queued_and_remaining_requests():
    clock = VirtualClock()
    stop = asyncio.Event()

    async def send(_entry):
        await clock.sleep(10.0)

    async def main():
        async def trigger():
            await clock.sleep(2.5)
            stop.set()

        task = asyncio.ensure_future(trigger())
        stats = await tr.replay(
            _entries([0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
            send,
            clock=clock,
            max_concurrency=1,
            max_queue=2,
            stop=stop,
        )
        await task
        return stats

    stats = run_virtual(clock, main())
    summary = stats.summary()
    assert summary["scheduled"] == 8 and summary["all_accounted"]
    assert stats.completed == 0 and stats.cancelled + stats.missed == 8


def test_stop_set_before_start_cancels_everything():
    stop = asyncio.Event()
    stop.set()
    stats, _ = _replay(_entries([0.0, 1.0, 2.0]), stop=stop)
    assert stats.cancelled == 3 and stats.summary()["all_accounted"]


def test_stop_while_waiting_for_the_last_requests():
    clock = VirtualClock()
    stop = asyncio.Event()

    async def send(_entry):
        await clock.sleep(100.0)

    async def main():
        async def trigger():
            await clock.sleep(5.0)
            stop.set()

        task = asyncio.ensure_future(trigger())
        stats = await tr.replay(_entries([0.0, 0.0]), send, clock=clock, max_concurrency=1, max_queue=1, stop=stop)
        await task
        return stats

    stats = run_virtual(clock, main())
    assert stats.cancelled == 2 and stats.summary()["all_accounted"] and stats.duration_s == 5.0


# ------------------------------------------------------------ bounded memory


class _FastClock:
    """Instant clock: sleeping only advances time, so 100k arrivals run in seconds."""

    def __init__(self):
        self._now = 0.0

    def now(self):
        return self._now

    async def sleep(self, seconds):
        self._now += max(0.0, seconds)
        await asyncio.sleep(0)


def _generated(count):
    for i in range(count):
        yield tr.TraceEntry(i, i * 0.001, 64, 16, str(i))


def _replay_generated(count, *, measure):
    async def send(_entry):
        await asyncio.sleep(0)

    async def main():
        return await tr.replay(
            _generated(count), send, clock=_FastClock(), max_concurrency=16, max_queue=16, tolerance_s=1e9
        )

    if not measure:
        return asyncio.run(main()), 0
    tracemalloc.start()
    try:
        stats = asyncio.run(main())
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return stats, peak


def test_memory_does_not_grow_with_trace_length():
    small, peak_small = _replay_generated(1_000, measure=True)
    large, peak_large = _replay_generated(10_000, measure=True)
    assert small.scheduled == 1_000 and large.scheduled == 10_000
    assert peak_large < peak_small * 2 + 1_000_000


def test_simulated_100k_trace_is_fully_accounted_within_the_bounds():
    stats, _ = _replay_generated(100_000, measure=False)
    summary = stats.summary()
    assert stats.scheduled == 100_000 and summary["all_accounted"]
    assert stats.peak_in_flight <= 16 and stats.peak_queue <= 16
    assert stats.completed + stats.missed == 100_000


def test_invalid_replay_parameters():
    for kwargs in (
        {"max_concurrency": 0},
        {"max_concurrency": True},
        {"max_concurrency": 1, "max_queue": -1},
        {"max_concurrency": 1, "tolerance_s": -1},
        {"max_concurrency": 1, "request_timeout_s": 0},
    ):
        with pytest.raises(ValueError):
            _replay(_entries([0.0]), **kwargs)


def test_replay_runs_on_the_real_clock_and_records_provenance(tmp_path):
    path = _write(tmp_path / "t.jsonl", ['{"offset_s": 0}', '{"offset_s": 0.01}'])
    manifest = tr.build_manifest(path)

    async def send(_entry):
        return None

    stats = asyncio.run(tr.replay(tr.iter_trace(path), send, max_concurrency=2, provenance={"manifest": manifest}))
    assert stats.completed == 2
    provenance = stats.summary()["provenance"]
    assert provenance["manifest"]["entries"] == 2 and provenance["max_concurrency"] == 2
    assert provenance["replay_schema_version"] == 1
    assert json.dumps(stats.summary())
