"""Dauerlast-Test fuer CPU- und GPU-Server unter gleichzeitiger Last."""

from __future__ import annotations

import asyncio
import contextlib
import os
import statistics
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from .i18n import _
from .capacity import CapacityLimitError
from .monitor import ResourceMonitor, strip_samples
from .utils import ensure_dir, utc_now_iso, write_json

_REQUEST_TIMEOUT_SECONDS = 300.0
_TICK_INTERVAL_SECONDS = 2.0


def _available_cpu_threads() -> int:
    """Return CPUs available to this process, respecting affinity/cgroups."""
    # This Linux-only API is resolved dynamically so portable type checks pass.
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    with contextlib.suppress(AttributeError, OSError):
        if callable(sched_getaffinity):
            affinity = sched_getaffinity(0)
            if affinity:
                return len(affinity)

    with contextlib.suppress(Exception):
        import psutil

        affinity = psutil.Process().cpu_affinity()
        if affinity:
            return len(affinity)

    return max(1, int(os.cpu_count() or 1))


def _optional_float(value: Any, fallback: float) -> float:
    return fallback if value in (None, "") else float(value)


def _partition_soak_profiles(
    cpu_profile: dict[str, Any],
    gpu_profile: dict[str, Any],
    soak_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Give CPU and GPU servers a bounded CPU-thread budget.

    Without this split a CPU-only llama-server can use all logical CPUs while
    the GPU server starts another CPU threadpool. On a 32-thread host this was
    observed as 32 + 16 runnable llama.cpp threads, reducing the CPU path from
    normal double-digit tok/s to below 1 tok/s and causing request timeouts.
    """
    cpu_runtime = dict(cpu_profile)
    gpu_runtime = dict(gpu_profile)
    total = _available_cpu_threads()
    enabled = bool(soak_cfg.get("thread_partition_enabled", True))

    settings: dict[str, Any] = {
        "thread_partition_enabled": enabled,
        "available_cpu_threads": total,
        "cpu_server_threads": cpu_runtime.get("threads"),
        "gpu_server_threads": gpu_runtime.get("threads"),
    }
    if not enabled:
        return cpu_runtime, gpu_runtime, settings

    if total <= 1:
        cpu_threads = gpu_threads = 1
    else:
        fraction = float(soak_cfg.get("cpu_thread_fraction", 0.75))
        fraction = min(0.95, max(0.05, fraction))
        raw_cpu = soak_cfg.get("cpu_threads")
        raw_gpu = soak_cfg.get("gpu_threads")

        if raw_cpu is not None and raw_cpu != "":
            cpu_threads = int(raw_cpu)
        elif raw_gpu is not None and raw_gpu != "":
            cpu_threads = total - int(raw_gpu)
        else:
            cpu_threads = round(total * fraction)

        cpu_threads = max(1, min(total - 1, cpu_threads))

        gpu_threads = int(raw_gpu) if raw_gpu is not None and raw_gpu != "" else total - cpu_threads
        gpu_threads = max(1, min(total - cpu_threads, gpu_threads))

    cpu_runtime["threads"] = cpu_threads
    gpu_runtime["threads"] = gpu_threads
    settings["cpu_server_threads"] = cpu_threads
    settings["gpu_server_threads"] = gpu_threads
    return cpu_runtime, gpu_runtime, settings


async def _one_completion(client: httpx.AsyncClient, base_url: str, cfg: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "prompt": cfg["prompt"],
        "n_predict": int(cfg["max_tokens"]),
        "temperature": float(cfg.get("temperature", 0.0)),
        "stream": False,
        "cache_prompt": False,
    }
    if cfg.get("seed") is not None:
        payload["seed"] = int(cfg["seed"])

    started = time.perf_counter()
    try:
        r = await client.post(
            base_url.rstrip("/") + "/completion",
            json=payload,
            timeout=float(cfg.get("request_timeout_seconds", _REQUEST_TIMEOUT_SECONDS)),
        )
        r.raise_for_status()
        data = r.json()
        duration = time.perf_counter() - started
        timings = data.get("timings") or {}
        tokens = timings.get("predicted_n") or timings.get("tokens_predicted") or 0
        tokens = int(tokens) if tokens else len((data.get("content") or "").split())
        return {
            "ok": True,
            "duration_seconds": duration,
            "output_tokens": tokens,
            "tps": (tokens / duration) if duration > 0 and tokens else 0.0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "duration_seconds": time.perf_counter() - started,
        }


async def _worker_loop(
    client: httpx.AsyncClient,
    base_url: str,
    cfg: dict[str, Any],
    deadline: float,
    start_ts: float,
    results: list[dict[str, Any]],
    lock: asyncio.Lock,
) -> None:
    while time.perf_counter() < deadline:
        result = await _one_completion(client, base_url, cfg)
        result["elapsed_seconds"] = time.perf_counter() - start_ts
        async with lock:
            results.append(result)
        await asyncio.sleep(0)


async def _drive_load(base_url: str, cfg: dict[str, Any], duration_seconds: float) -> list[dict[str, Any]]:
    start_ts = time.perf_counter()
    deadline = start_ts + duration_seconds
    results: list[dict[str, Any]] = []
    lock = asyncio.Lock()
    async with httpx.AsyncClient() as client:
        workers = [
            _worker_loop(client, base_url, cfg, deadline, start_ts, results, lock)
            for _ in range(max(1, int(cfg.get("concurrency", 1))))
        ]
        await asyncio.gather(*workers)
    return results


async def _tick_loop(
    deadline: float,
    monitor: ResourceMonitor,
    on_tick: Callable[[float, dict[str, Any] | None], None] | None,
) -> None:
    if not on_tick:
        return
    while time.perf_counter() < deadline:
        remaining = max(0.0, deadline - time.perf_counter())
        with contextlib.suppress(Exception):
            on_tick(remaining, monitor.latest())
        await asyncio.sleep(_TICK_INTERVAL_SECONDS)


async def _drive_both(
    cpu_url: str,
    gpu_url: str,
    cpu_cfg: dict[str, Any],
    gpu_cfg: dict[str, Any],
    duration_seconds: float,
    monitor: ResourceMonitor,
    on_tick: Callable[[float, dict[str, Any] | None], None] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    deadline = time.perf_counter() + duration_seconds
    cpu_results, gpu_results, _ = await asyncio.gather(
        _drive_load(cpu_url, cpu_cfg, duration_seconds),
        _drive_load(gpu_url, gpu_cfg, duration_seconds),
        _tick_loop(deadline, monitor, on_tick),
    )
    return cpu_results, gpu_results


def _bucket_avg_tps(
    ok_results: list[dict[str, Any]],
    lo_frac: float,
    hi_frac: float,
    duration_seconds: float,
) -> float | None:
    lo, hi = duration_seconds * lo_frac, duration_seconds * hi_frac
    window = [r["tps"] for r in ok_results if lo <= r["elapsed_seconds"] <= hi and r.get("tps")]
    return statistics.fmean(window) if window else None


def _summarize_load(
    results: list[dict[str, Any]],
    duration_seconds: float,
    throttle_drop_fraction: float,
) -> dict[str, Any]:
    ok = [r for r in results if r.get("ok")]
    summary: dict[str, Any] = {
        "requests": len(results),
        "successful": len(ok),
        "failed": len(results) - len(ok),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in ok),
        "throttling_suspected": False,
    }
    tps_values = [r["tps"] for r in ok if r.get("tps")]
    summary["avg_tps"] = statistics.fmean(tps_values) if tps_values else None
    if not ok:
        summary["note"] = "Keine erfolgreichen Anfragen."
        return summary

    early = _bucket_avg_tps(ok, 0.1, 0.3, duration_seconds)
    late = _bucket_avg_tps(ok, 0.7, 1.0, duration_seconds)
    summary["early_window_avg_tps"] = early
    summary["late_window_avg_tps"] = late
    if early and late and early > 0:
        drop = (early - late) / early
        summary["tps_drop_fraction"] = drop
        if drop >= throttle_drop_fraction:
            summary["throttling_suspected"] = True
            summary["note"] = (
                f"Tokens/s sind von frueh ({early:.1f} t/s) zu spaet im Lauf ({late:.1f} t/s) "
                f"um {drop * 100:.0f}% gefallen - moeglicherweise thermisches Throttling."
            )
    return summary


def _soak_status(
    cpu_summary: dict[str, Any],
    gpu_summary: dict[str, Any],
) -> tuple[str, str | None]:
    """Ein Soak-Lauf ist nur gueltig, wenn beide Lastpfade Antworten liefern."""
    failed_paths = []
    if int(cpu_summary.get("successful") or 0) == 0:
        failed_paths.append("CPU")
    if int(gpu_summary.get("successful") or 0) == 0:
        failed_paths.append("GPU")
    if failed_paths:
        return (
            "failed",
            "Keine erfolgreichen Anfragen im Dauerlasttest auf: " + ", ".join(failed_paths) + ".",
        )
    return "ok", None


def run_soak_test(
    backend: Any,
    model_path: str,
    cpu_profile: dict[str, Any],
    gpu_profile: dict[str, Any],
    soak_cfg: dict[str, Any],
    bench_cfg: dict[str, Any],
    out_dir: Path,
    duration_seconds: int,
    label: str,
    on_tick: Callable[[float, dict[str, Any] | None], None] | None = None,
) -> dict[str, Any]:
    """Startet CPU- und GPU-Server gleichzeitig und misst Dauerlast."""
    host = soak_cfg.get("host", "127.0.0.1")
    cpu_url = f"http://{host}:{soak_cfg['cpu_port']}"
    gpu_url = f"http://{host}:{soak_cfg['gpu_port']}"
    log_dir = ensure_dir(out_dir / f"soak_{label}")
    started_at = utc_now_iso()
    started = time.perf_counter()

    cpu_proc = gpu_proc = None
    common_load_cfg = {
        "prompt": soak_cfg.get("prompt"),
        "max_tokens": soak_cfg.get("max_tokens", 256),
        "temperature": soak_cfg.get("temperature", 0.0),
        "seed": soak_cfg.get("seed"),
    }
    default_timeout = float(soak_cfg.get("request_timeout_seconds", _REQUEST_TIMEOUT_SECONDS))
    cpu_timeout = _optional_float(soak_cfg.get("cpu_request_timeout_seconds"), default_timeout)
    gpu_timeout = _optional_float(soak_cfg.get("gpu_request_timeout_seconds"), default_timeout)
    gpu_concurrency_raw = soak_cfg.get("gpu_concurrency")
    # Explicit None checks also narrow the optional value for type checkers;
    # absent/empty overrides retain the shared-concurrency fallback.
    gpu_concurrency = (
        int(soak_cfg.get("concurrency", 2))
        if gpu_concurrency_raw is None or gpu_concurrency_raw == ""
        else int(gpu_concurrency_raw)
    )
    cpu_load_cfg = {
        **common_load_cfg,
        "concurrency": int(soak_cfg.get("cpu_concurrency", 1)),
        "request_timeout_seconds": cpu_timeout,
    }
    gpu_load_cfg = {
        **common_load_cfg,
        "concurrency": gpu_concurrency,
        "request_timeout_seconds": gpu_timeout,
    }
    cpu_runtime_profile, gpu_runtime_profile, thread_settings = _partition_soak_profiles(
        cpu_profile, gpu_profile, soak_cfg
    )
    result: dict[str, Any]
    monitor: ResourceMonitor | None = None
    telemetry: dict[str, Any] = {}
    failed_result: dict[str, Any] | None = None
    cleanup_errors: list[str] = []
    wall = 0.0  # wird nur bei erfolgreichem Lauf gesetzt; bei failed_result nie verwendet
    try:
        cpu_endpoint_cfg = {
            "base_url": cpu_url,
            "context_size": soak_cfg.get("context_size", 8192),
            "parallel_slots": cpu_load_cfg["concurrency"],
        }
        gpu_endpoint_cfg = {
            "base_url": gpu_url,
            "context_size": soak_cfg.get("context_size", 8192),
            "parallel_slots": gpu_load_cfg["concurrency"],
        }
        cpu_proc, _cpu_cmd = backend.start_server(
            model_path,
            cpu_runtime_profile,
            cpu_endpoint_cfg,
            bench_cfg,
            log_dir / "cpu-server.log",
        )
        gpu_proc, _gpu_cmd = backend.start_server(
            model_path,
            gpu_runtime_profile,
            gpu_endpoint_cfg,
            bench_cfg,
            log_dir / "gpu-server.log",
        )
        startup_timeout = float(soak_cfg.get("startup_timeout_seconds", 300))
        backend.wait_health(cpu_url, startup_timeout, proc=cpu_proc)
        backend.wait_health(gpu_url, startup_timeout, proc=gpu_proc)

        monitor = ResourceMonitor(float(soak_cfg.get("sample_interval_seconds", 2.0)))
        monitor.set_target_pids(
            [
                pid
                for pid in (getattr(cpu_proc, "pid", None), getattr(gpu_proc, "pid", None))
                if pid
            ]
        )
        monitor.start()

        cpu_results, gpu_results = asyncio.run(
            _drive_both(
                cpu_url,
                gpu_url,
                cpu_load_cfg,
                gpu_load_cfg,
                float(duration_seconds),
                monitor,
                on_tick,
            )
        )
        wall = time.perf_counter() - started
    except CapacityLimitError as exc:
        failed_result = {"kind": "soak", "label": label, "status": "skipped_capacity", "error": str(exc)}
    except Exception as exc:
        failed_result = {"kind": "soak", "label": label, "status": "failed", "error": str(exc),
                         "traceback": traceback.format_exc()}
    except BaseException:
        # Preserve interruption evidence while keeping Ctrl+C/cancellation
        # semantics: cleanup and persistence run before propagating it.
        failed_result = {"kind": "soak", "label": label, "status": "aborted",
                         "error": _("Dauerlasttest abgebrochen.")}
        raise
    finally:
        if monitor is not None:
            try:
                telemetry = monitor.stop()
            except Exception as exc:
                cleanup_errors.append(f"monitor: {exc}")
        # A failed GPU cleanup must not prevent CPU cleanup (or vice versa).
        for name, process in (("gpu", gpu_proc), ("cpu", cpu_proc)):
            if process is not None:
                try:
                    backend.stop_server(process)
                except Exception as exc:
                    cleanup_errors.append(f"{name}: {exc}")
        if failed_result is not None:
            failed_result.update(started_at=started_at, duration_seconds=time.perf_counter() - started,
                                 requested_duration_seconds=duration_seconds, telemetry=telemetry)
            if cleanup_errors:
                failed_result["cleanup_errors"] = cleanup_errors
                if failed_result["status"] != "aborted":
                    failed_result["status"] = "failed"
            write_json(log_dir / "raw_soak.json", failed_result)

    if failed_result is not None:
        return {**failed_result, "telemetry": strip_samples(telemetry)}

    drop_fraction = float(soak_cfg.get("throttle_tps_drop_fraction", 0.15))
    cpu_summary = _summarize_load(cpu_results, float(duration_seconds), drop_fraction)
    gpu_summary = _summarize_load(gpu_results, float(duration_seconds), drop_fraction)
    status, error = _soak_status(cpu_summary, gpu_summary)

    result = {
        "kind": "soak",
        "label": label,
        "status": status,
        "started_at": started_at,
        "duration_seconds": wall,
        "requested_duration_seconds": duration_seconds,
        "cpu_profile": cpu_profile.get("name"),
        "gpu_profile": gpu_profile.get("name"),
        "load_settings": {
            "cpu_concurrency": cpu_load_cfg["concurrency"],
            "gpu_concurrency": gpu_load_cfg["concurrency"],
            "cpu_request_timeout_seconds": cpu_load_cfg["request_timeout_seconds"],
            "gpu_request_timeout_seconds": gpu_load_cfg["request_timeout_seconds"],
            **thread_settings,
        },
        "cpu": cpu_summary,
        "gpu": gpu_summary,
        "throttling_suspected": bool(
            cpu_summary["throttling_suspected"] or gpu_summary["throttling_suspected"]
        ),
        "telemetry": strip_samples(telemetry),
    }
    if error:
        result["error"] = error
    if cleanup_errors:
        result["status"] = "failed"
        result["cleanup_errors"] = cleanup_errors
        result["error"] = _("Fehler beim Aufraeumen des Dauerlasttests.")
    write_json(log_dir / "raw_soak.json", {**result, "telemetry": telemetry})
    return result


def find_soak_profiles(
    model: dict[str, Any],
    soak_cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Waehlt CPU- und GPU-Profil fuer den Soak-Test."""
    profiles = model.get("profiles") or []

    def _by_name(name: str | None) -> dict[str, Any] | None:
        if not name:
            return None
        return next((p for p in profiles if p.get("name") == name), None)

    cpu_profile = _by_name(soak_cfg.get("cpu_profile")) or next(
        (p for p in profiles if int(p.get("gpu_layers", -1)) == 0),
        None,
    )
    gpu_profile = _by_name(soak_cfg.get("gpu_profile")) or next(
        (p for p in profiles if int(p.get("gpu_layers", -1)) != 0),
        None,
    )
    return cpu_profile, gpu_profile
