import json
import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from llmbench.capacity import CapacityLimitError
from llmbench.soak import (
    _partition_soak_profiles,
    _summarize_load,
    find_soak_profiles,
    run_soak_test,
)


# --------------------------------------------------------------------------- find_soak_profiles

def _model(profiles):
    return {"name": "M", "profiles": profiles}


def test_find_soak_profiles_auto_detects_by_gpu_layers():
    model = _model([
        {"name": "Full-GPU", "gpu_layers": -1},
        {"name": "CPU-Only", "gpu_layers": 0},
    ])
    cpu, gpu = find_soak_profiles(model, {})
    assert cpu["name"] == "CPU-Only"
    assert gpu["name"] == "Full-GPU"


def test_find_soak_profiles_prefers_explicit_names():
    model = _model([
        {"name": "Full-GPU", "gpu_layers": -1},
        {"name": "CPU-Only", "gpu_layers": 0},
        {"name": "Hybrid", "gpu_layers": 20},
    ])
    cpu, gpu = find_soak_profiles(model, {"gpu_profile": "Hybrid"})
    assert cpu["name"] == "CPU-Only"
    assert gpu["name"] == "Hybrid"


def test_find_soak_profiles_returns_none_when_no_cpu_profile_exists():
    model = _model([{"name": "Full-GPU", "gpu_layers": -1}])
    cpu, gpu = find_soak_profiles(model, {})
    assert cpu is None
    assert gpu["name"] == "Full-GPU"


def test_find_soak_profiles_handles_model_without_profiles():
    assert find_soak_profiles({"name": "M"}, {}) == (None, None)


# --------------------------------------------------------------------------- _summarize_load

def test_summarize_load_reports_zero_successful_without_a_note_crash():
    summary = _summarize_load([{"ok": False, "error": "boom"}], duration_seconds=60, throttle_drop_fraction=0.15)
    assert summary["successful"] == 0
    assert summary["failed"] == 1
    assert summary["avg_tps"] is None
    assert summary["throttling_suspected"] is False
    assert "note" in summary


def _result(elapsed, tps):
    return {"ok": True, "elapsed_seconds": elapsed, "output_tokens": 100, "tps": tps}


def test_summarize_load_detects_throttling_from_tps_drop():
    duration = 100.0
    results = [_result(20, 100.0), _result(25, 100.0), _result(90, 50.0), _result(95, 50.0)]
    summary = _summarize_load(results, duration, throttle_drop_fraction=0.15)
    assert summary["early_window_avg_tps"] == pytest.approx(100.0)
    assert summary["late_window_avg_tps"] == pytest.approx(50.0)
    assert summary["tps_drop_fraction"] == pytest.approx(0.5)
    assert summary["throttling_suspected"] is True
    assert "Throttling" in summary["note"]


def test_summarize_load_stable_tps_is_not_flagged_as_throttling():
    duration = 100.0
    results = [_result(20, 100.0), _result(90, 98.0)]
    summary = _summarize_load(results, duration, throttle_drop_fraction=0.15)
    assert summary["throttling_suspected"] is False


# --------------------------------------------------------------------------- run_soak_test

class _FakeBackend:
    def __init__(self, fail_health=False):
        self.started: list[tuple[str, str]] = []
        self.stopped: list[int] = []
        self._fail_health = fail_health
        self._next_pid = 1000

    def start_server(self, _model_path, profile, endpoint_cfg, _bench_cfg, _log_path):
        self._next_pid += 1
        self.started.append((profile.get("name"), endpoint_cfg["base_url"]))
        proc = SimpleNamespace(pid=self._next_pid)
        return proc, f"fake-cmd --port {endpoint_cfg['base_url']}"

    def wait_health(self, base_url, _timeout_s, _headers=None, proc=None):  # noqa: ARG002
        if self._fail_health:
            raise TimeoutError(f"{base_url} wurde nicht bereit")
        return 0.05

    def stop_server(self, proc):
        self.stopped.append(proc.pid)


def _ok_response_handler(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"content": "hallo welt", "timings": {"predicted_n": 8}})


def _patched_async_client(monkeypatch, transport):
    class _PatchedAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("llmbench.soak.httpx.AsyncClient", _PatchedAsyncClient)


def _soak_cfg(**overrides):
    cfg = {
        "host": "127.0.0.1",
        "cpu_port": 8090,
        "gpu_port": 8091,
        "sample_interval_seconds": 0.1,
        "concurrency": 1,
        "max_tokens": 8,
        "temperature": 0.0,
        "seed": 42,
        "context_size": 2048,
        "startup_timeout_seconds": 5,
        "throttle_tps_drop_fraction": 0.15,
        "prompt": "hallo",
    }
    cfg.update(overrides)
    return cfg


def test_run_soak_test_drives_both_servers_and_reports_status_ok(tmp_path: Path, monkeypatch):
    _patched_async_client(monkeypatch, httpx.MockTransport(_ok_response_handler))
    backend = _FakeBackend()

    result = run_soak_test(
        backend, "model.gguf",
        {"name": "CPU-Only", "gpu_layers": 0}, {"name": "Full-GPU", "gpu_layers": -1},
        _soak_cfg(), {"batch_size": 2048}, tmp_path, duration_seconds=2, label="short",
    )

    assert result["status"] == "ok"
    assert result["cpu"]["successful"] > 0
    assert result["gpu"]["successful"] > 0
    assert {name for name, _url in backend.started} == {"CPU-Only", "Full-GPU"}
    assert len(backend.stopped) == 2
    assert (tmp_path / "soak_short" / "raw_soak.json").exists()
    saved = json.loads((tmp_path / "soak_short" / "raw_soak.json").read_text())
    assert saved["telemetry"]["sample_count"] >= 0


@pytest.mark.parametrize("gpu_concurrency,expected", [(3, 3), (None, 4), ("", 4)])
def test_run_soak_test_uses_separate_cpu_gpu_concurrency_and_timeouts(tmp_path: Path, monkeypatch, gpu_concurrency, expected):
    _patched_async_client(monkeypatch, httpx.MockTransport(_ok_response_handler))
    backend = _FakeBackend()

    result = run_soak_test(
        backend, "model.gguf",
        {"name": "CPU-Only", "gpu_layers": 0}, {"name": "Full-GPU", "gpu_layers": -1},
        _soak_cfg(
            concurrency=4,
            cpu_concurrency=1,
            gpu_concurrency=gpu_concurrency,
            cpu_request_timeout_seconds=420,
            gpu_request_timeout_seconds=180,
        ),
        {"batch_size": 2048},
        tmp_path,
        duration_seconds=1,
        label="split-load",
    )

    assert result["status"] == "ok"
    settings = result["load_settings"]
    assert settings["cpu_concurrency"] == 1
    assert settings["gpu_concurrency"] == expected
    assert settings["cpu_request_timeout_seconds"] == 420.0
    assert settings["gpu_request_timeout_seconds"] == 180.0
    assert settings["cpu_server_threads"] >= 1
    assert settings["gpu_server_threads"] >= 1
    started = dict(backend.started)
    assert started["CPU-Only"].endswith(":8090")
    assert started["Full-GPU"].endswith(":8091")


def test_partition_soak_profiles_uses_75_25_thread_budget_without_mutating(monkeypatch):
    monkeypatch.setattr("llmbench.soak._available_cpu_threads", lambda: 32)
    cpu = {"name": "CPU-Only", "gpu_layers": 0, "threads": "auto"}
    gpu = {"name": "Full-GPU", "gpu_layers": -1, "threads": "auto"}

    cpu_runtime, gpu_runtime, settings = _partition_soak_profiles(
        cpu, gpu, {"thread_partition_enabled": True, "cpu_thread_fraction": 0.75}
    )

    assert cpu_runtime["threads"] == 24
    assert gpu_runtime["threads"] == 8
    assert settings["available_cpu_threads"] == 32
    assert settings["cpu_server_threads"] == 24
    assert settings["gpu_server_threads"] == 8
    assert cpu["threads"] == "auto"
    assert gpu["threads"] == "auto"


def test_partition_soak_profiles_respects_explicit_budget_without_oversubscription(monkeypatch):
    monkeypatch.setattr("llmbench.soak._available_cpu_threads", lambda: 16)
    cpu_runtime, gpu_runtime, settings = _partition_soak_profiles(
        {"name": "CPU", "gpu_layers": 0},
        {"name": "GPU", "gpu_layers": -1},
        {"thread_partition_enabled": True, "cpu_threads": 12, "gpu_threads": 10},
    )

    assert cpu_runtime["threads"] == 12
    assert gpu_runtime["threads"] == 4
    assert settings["cpu_server_threads"] + settings["gpu_server_threads"] == 16


@pytest.mark.parametrize("cpu_threads,gpu_threads,expected", [
    (None, None, (12, 4)), ("", "", (12, 4)),
    (None, 5, (11, 5)), (5, None, (5, 11)), ("6", "3", (6, 3)),
])
def test_partition_soak_profiles_keeps_optional_thread_overrides(monkeypatch, cpu_threads, gpu_threads, expected):
    monkeypatch.setattr("llmbench.soak._available_cpu_threads", lambda: 16)
    cpu, gpu, _settings = _partition_soak_profiles(
        {"gpu_layers": 0}, {"gpu_layers": -1},
        {"cpu_threads": cpu_threads, "gpu_threads": gpu_threads},
    )
    assert (cpu["threads"], gpu["threads"]) == expected


def test_run_soak_test_marks_gpu_capacity_preflight_as_skipped(tmp_path: Path, monkeypatch):
    _patched_async_client(monkeypatch, httpx.MockTransport(_ok_response_handler))

    class _CapacityBackend(_FakeBackend):
        def start_server(self, _model_path, profile, endpoint_cfg, _bench_cfg, _log_path):
            if int(profile.get("gpu_layers", -1)) != 0:
                raise CapacityLimitError("Full-GPU passt nicht in den erkannten VRAM.")
            return super().start_server(_model_path, profile, endpoint_cfg, _bench_cfg, _log_path)

    backend = _CapacityBackend()
    result = run_soak_test(
        backend, "huge.gguf",
        {"name": "CPU-Only", "gpu_layers": 0},
        {"name": "Full-GPU", "gpu_layers": -1},
        _soak_cfg(), {"batch_size": 2048}, tmp_path,
        duration_seconds=1, label="capacity",
    )

    assert result["status"] == "skipped_capacity"
    assert "VRAM" in result["error"]
    assert len(backend.stopped) == 1
    saved = json.loads((tmp_path / "soak_capacity" / "raw_soak.json").read_text())
    assert saved["status"] == "skipped_capacity"


def test_run_soak_test_stops_servers_and_reports_failure_when_health_check_fails(tmp_path: Path, monkeypatch):
    _patched_async_client(monkeypatch, httpx.MockTransport(_ok_response_handler))
    backend = _FakeBackend(fail_health=True)

    result = run_soak_test(
        backend, "model.gguf",
        {"name": "CPU-Only", "gpu_layers": 0}, {"name": "Full-GPU", "gpu_layers": -1},
        _soak_cfg(), {"batch_size": 2048}, tmp_path, duration_seconds=1, label="short",
    )

    assert result["status"] == "failed"
    assert "error" in result
    # Both servers were started before the health check failed, so both must be stopped.
    assert len(backend.stopped) == len(backend.started)


def test_run_soak_test_invokes_on_tick_with_remaining_time(tmp_path: Path, monkeypatch):
    _patched_async_client(monkeypatch, httpx.MockTransport(_ok_response_handler))
    backend = _FakeBackend()
    ticks: list[float] = []

    run_soak_test(
        backend, "model.gguf",
        {"name": "CPU-Only", "gpu_layers": 0}, {"name": "Full-GPU", "gpu_layers": -1},
        _soak_cfg(sample_interval_seconds=0.1), {"batch_size": 2048}, tmp_path,
        duration_seconds=2, label="short", on_tick=lambda remaining, _sample: ticks.append(remaining),
    )

    assert len(ticks) >= 1


@pytest.mark.parametrize("outcome", ["error", "interrupt"])
def test_soak_failure_stops_monitor_and_both_servers_and_persists_evidence(tmp_path, monkeypatch, outcome):
    backend = _FakeBackend()
    stops = []

    class Monitor:
        def __init__(self, _interval):
            pass

        def set_target_pids(self, _pids):
            pass

        def start(self):
            pass

        def stop(self):
            stops.append("monitor")
            return {"sample_count": 1, "samples": [{"ts": 1}], "telemetry_source": "fixture"}

    async def fail(*_args, **_kwargs):
        if outcome == "interrupt":
            raise asyncio.CancelledError()
        raise RuntimeError("load failed")

    monkeypatch.setattr("llmbench.soak.ResourceMonitor", Monitor)
    monkeypatch.setattr("llmbench.soak._drive_both", fail)
    args = (backend, "model.gguf", {"name": "CPU", "gpu_layers": 0}, {"name": "GPU", "gpu_layers": -1},
            _soak_cfg(), {}, tmp_path)
    if outcome == "interrupt":
        with pytest.raises(asyncio.CancelledError):
            run_soak_test(*args, duration_seconds=28800, label="failure")
    else:
        assert run_soak_test(*args, duration_seconds=28800, label="failure")["status"] == "failed"
    report = json.loads((tmp_path / "soak_failure" / "raw_soak.json").read_text())
    assert report["status"] == ("aborted" if outcome == "interrupt" else "failed")
    assert report["telemetry"]["sample_count"] == 1
    assert report["requested_duration_seconds"] == 28800
    assert report["duration_seconds"] < 28800
    assert stops == ["monitor"] and len(backend.stopped) == 2


def test_gpu_cleanup_error_does_not_skip_cpu_cleanup_or_report_success(tmp_path, monkeypatch):
    backend = _FakeBackend()
    attempted = []

    def stop(process):
        attempted.append(process)
        if len(attempted) == 1:
            raise RuntimeError("GPU stop failed")

    async def completed(*_args, **_kwargs):
        request = {"ok": True, "output_tokens": 1, "tps": 1, "elapsed_seconds": 1}
        return [request], [request]

    monkeypatch.setattr(backend, "stop_server", stop)
    monkeypatch.setattr("llmbench.soak._drive_both", completed)
    result = run_soak_test(backend, "model.gguf", {"name": "CPU", "gpu_layers": 0},
                           {"name": "GPU", "gpu_layers": -1}, _soak_cfg(), {}, tmp_path, 1, "cleanup")
    assert len(attempted) == 2 and result["status"] == "failed"
    saved = json.loads((tmp_path / "soak_cleanup" / "raw_soak.json").read_text())
    assert saved["cleanup_errors"] == ["gpu: GPU stop failed"]
