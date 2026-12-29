from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import re
import statistics
import subprocess
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .config import normalize_flash_attention
from .http_bench import (
    API_STYLE_LLAMA_CPP,
    API_STYLE_LLAMA_CPP_CHAT,
    build_filler_prompt,
    one_completion_async,
    sanity_completion_async,
)
from .load_scheduler import MonotonicClock, build_plan, run_plan
from .monitor import ResourceMonitor, strip_samples
from .i18n import _
from .llama_flags import load_flags, no_op_offload_flags
from .request_metrics import RequestTrace, SloProfile, summarize as summarize_request_metrics
from .token_calibration import (
    REASON_NO_TOKENIZER,
    TokenizerAdapter,
    calibration_record,
    resolve_tokenizer_from_config,
    summarize_records,
)
from .trace_replay import FaultPlan, TraceEntry, build_manifest, inject_faults, iter_trace, replay as replay_trace
from .utils import (
    auth_headers,
    format_exit_code,
    kill_process_tree,
    log_tail,
    redact_command,
    resolve_executable,
    utc_now_iso,
    write_json,
)

MAX_IN_MEMORY_TRACES = 5000


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)


async def run_sanity_check(
    base_url: str,
    cfg: dict[str, Any],
    quality_gate_cfg: dict[str, Any],
) -> tuple[bool, str]:
    """Prueft Quality-Gate-Prompts ueber den konfigurierten API-Dialekt."""
    tests = quality_gate_cfg.get("tests", [])
    if not tests:
        return True, "Keine Tests im Quality Gate definiert."

    passed = 0
    errors: list[str] = []
    api_style = api_style_for(cfg)

    async with httpx.AsyncClient(headers=auth_headers(cfg)) as client:
        for i, test in enumerate(tests):
            prompt = str(test.get("prompt", ""))
            expected_regex = test.get("expected_regex")
            request_cfg = dict(cfg)
            request_cfg["max_tokens"] = int(test.get("max_tokens", 50))
            request_cfg["temperature"] = 0.0
            request_cfg["timeout_seconds"] = float(
                test.get("timeout_seconds", cfg.get("timeout_seconds", 30))
            )
            try:
                content = await sanity_completion_async(
                    client,
                    base_url,
                    prompt,
                    request_cfg,
                    api_style=api_style,
                )
                if expected_regex:
                    if re.search(str(expected_regex), content):
                        passed += 1
                    else:
                        errors.append(
                            f"Test {i+1} fehlgeschlagen. Erwartet Regex "
                            f"'{expected_regex}', erhalten: {content!r}"
                        )
                else:
                    passed += 1
            except Exception as exc:
                errors.append(f"Test {i+1} Fehler: {exc}")

    if errors:
        return False, "; ".join(errors)
    return True, f"Sanity check bestanden ({passed}/{len(tests)} Tests)."


def _exited_code(proc: Any) -> int | None:
    """Exitcode, falls der Prozess schon beendet ist - sonst None (auch fuer Attrappen ohne poll)."""
    poll = getattr(proc, "poll", None)
    if not callable(poll):
        return None
    try:
        code = poll()
    except Exception:
        return None
    return code if isinstance(code, int) else None


def server_exit_message(proc: Any, code: int) -> str:
    """Fehlermeldung mit dem echten Grund, statt nur "All connection attempts failed"."""
    log_path = getattr(proc, "_llmbench_log_path", None)
    log_file = getattr(proc, "_llmbench_log_file", None)
    if log_file is not None:
        with contextlib.suppress(Exception):
            log_file.flush()
    message = _("llama-server hat sich beim Start beendet ({reason}).").format(reason=format_exit_code(code))
    tail = log_tail(log_path)
    if tail:
        message += "\n" + _("Letzte Zeilen aus dem Server-Log:") + "\n" + tail
    if log_path:
        message += "\n" + _("Vollstaendiges Log: {path}").format(path=log_path)
    return message


async def wait_health_async(
    base_url: str,
    timeout_s: float,
    headers: dict[str, str] | None = None,
    proc: Any = None,
    path: str = "/health",
    check_alive: Callable[[], None] | None = None,
) -> float:
    """Wartet, bis ``path`` antwortet.

    Mit ``proc`` wird bei jedem Versuch geprueft, ob der Server noch laeuft:
    ein sofort abgestuerzter llama-server wird dann direkt mit Exitcode und
    Log-Auszug gemeldet, statt erst nach ``timeout_s`` mit einem nichtssagenden
    Verbindungsfehler.
    """
    started = time.monotonic()
    deadline = started + timeout_s
    last_error = ""

    # Check before constructing the HTTP client as well. On slow Windows CI
    # runners client initialization alone can consume a very short timeout;
    # without this poll an already-dying server may be reported as a generic
    # health timeout instead of with its real exit code.
    if check_alive:
        check_alive()
    code = _exited_code(proc)
    if code is not None:
        raise RuntimeError(server_exit_message(proc, code))

    async with httpx.AsyncClient() as client:
        while time.monotonic() < deadline:
            if check_alive:
                check_alive()
            code = _exited_code(proc)
            if code is not None:
                raise RuntimeError(server_exit_message(proc, code))
            try:
                r = await client.get(
                    base_url.rstrip("/") + path, timeout=5, headers=headers or {}
                )
                if r.status_code == 200:
                    return time.monotonic() - started
                last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as exc:
                last_error = str(exc)
            await asyncio.sleep(1)
    # Der letzte Versuch kann bis zu 5 s haengen - endete der Prozess in dieser
    # Zeit, soll trotzdem sein Exitcode samt Log gemeldet werden.
    if check_alive:
        check_alive()
    code = _exited_code(proc)
    if code is not None:
        raise RuntimeError(server_exit_message(proc, code))
    message = _("llama-server wurde nicht bereit: {error}").format(error=last_error)
    log_path = getattr(proc, "_llmbench_log_path", None)
    tail = log_tail(log_path)
    if tail:
        message += "\n" + _("Letzte Zeilen aus dem Server-Log:") + "\n" + tail
    raise TimeoutError(message)


def wait_health(
    base_url: str,
    timeout_s: float,
    headers: dict[str, str] | None = None,
    proc: Any = None,
    path: str = "/health",
    check_alive: Callable[[], None] | None = None,
) -> float:
    """Synchronous wrapper using nested event loop compatibility."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(wait_health_async(base_url, timeout_s, headers, proc, path=path, check_alive=check_alive))

    return loop.run_until_complete(wait_health_async(base_url, timeout_s, headers, proc, path=path, check_alive=check_alive))


def port_in_use(host: str, port: int) -> bool:
    """True, wenn auf host:port schon etwas lauscht (z. B. ein haengengebliebener llama-server)."""
    import socket

    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def start_llama_server(
    exe: str,
    model_path: str,
    profile: dict[str, Any],
    endpoint_cfg: dict[str, Any],
    bench_cfg: dict[str, Any],
    log_path: Path,
) -> tuple[subprocess.Popen[Any], str]:
    """Startet llama-server mit denselben Kernparametern wie llama-bench."""
    exe = resolve_executable(exe)
    parsed = urlparse(endpoint_cfg["base_url"])
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8080
    gpu_layers = profile.get("gpu_layers", -1)
    server_ngl = "all" if str(gpu_layers) == "-1" else str(gpu_layers)

    cmd = [
        exe,
        "-m", model_path,
        "--host", host,
        "--port", str(port),
        "-c", str(endpoint_cfg["context_size"]),
        "-np", str(endpoint_cfg["parallel_slots"]),
        "-ngl", server_ngl,
    ]
    # CPU-only: Modell muss vollstaendig in den RAM geladen werden.
    is_cpu_only = str(gpu_layers) == "0"
    cmd += load_flags(
        exe,
        no_mmap=bool(profile.get("no_mmap")) or is_cpu_only,
        mlock=bool(profile.get("mlock")),
    )
    if is_cpu_only:
        # Ein CUDA-Build darf bei CPU-only weder Layer noch Host-Tensor-
        # Operationen auf einen Beschleuniger auslagern.
        cmd.extend(["-dev", "none"])
        cmd += no_op_offload_flags(exe, benchmark=False)

    if endpoint_cfg.get("fit"):
        cmd.append("--fit")
        if str(endpoint_cfg["fit"]).lower() == "on":
            cmd.append("on")
    if endpoint_cfg.get("fit_target"):
        cmd.extend(["--fit-target", str(endpoint_cfg["fit_target"])])
    if endpoint_cfg.get("jinja"):
        cmd.append("--jinja")

    reasoning = endpoint_cfg.get("reasoning")
    if reasoning is not None:
        if isinstance(reasoning, bool):
            if reasoning:
                cmd.append("--reasoning")
        else:
            cmd.extend(["--reasoning", str(reasoning)])
    cmd += [
        "-b", str(bench_cfg["batch_size"]),
        "-ub", str(bench_cfg["ubatch_size"]),
        "-fa", normalize_flash_attention(bench_cfg.get("flash_attention", "auto")),
        "-ctk", str(bench_cfg.get("cache_type_k", "f16")),
        "-ctv", str(bench_cfg.get("cache_type_v", "f16")),
        "--no-cache-prompt",
        "--metrics",
    ]
    threads = profile.get("threads", "auto")
    if threads not in (None, "auto", -1):
        cmd.extend(["-t", str(threads)])
    if profile.get("cpu_moe_layers") is not None:
        cmd.extend(["-ncmoe", str(profile["cpu_moe_layers"])])
    if profile.get("device") and not is_cpu_only:
        cmd.extend(["-dev", str(profile["device"])])
    if profile.get("tensor_split"):
        cmd.extend(["-ts", str(profile["tensor_split"])])
    if endpoint_cfg.get("api_key"):
        cmd.extend(["--api-key", str(endpoint_cfg["api_key"])])
    for item in endpoint_cfg.get("server_additional_args", []) or []:
        cmd.append(str(item))

    if port_in_use(host, port):
        raise RuntimeError(
            _("Port {port} ist bereits belegt (laeuft noch ein anderer llama-server?).").format(port=port)
        )

    log_f = open(log_path, "w", encoding="utf-8")  # noqa: SIM115
    try:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
    except Exception:
        log_f.close()
        raise
    proc._llmbench_log_file = log_f  # type: ignore[attr-defined]
    proc._llmbench_log_path = str(log_path)  # type: ignore[attr-defined]
    return proc, redact_command(cmd)


def stop_llama_server(proc: subprocess.Popen[Any]) -> None:
    kill_process_tree(proc)
    with contextlib.suppress(Exception):
        proc._llmbench_log_file.close()  # type: ignore[attr-defined]


def api_style_for(cfg: dict[str, Any]) -> str:
    """API-Dialekt fuer diesen Endpoint.

    Historisch kannte llmbench nur llama.cpp und dort die Unterscheidung
    "Chat-Format ja/nein". Das ist jetzt nur noch einer von mehreren Dialekten;
    ``api_style`` kann explizit gesetzt werden, sonst gilt die alte Regel.
    """
    explicit = cfg.get("api_style")
    if explicit:
        return str(explicit)
    return API_STYLE_LLAMA_CPP_CHAT if cfg.get("chat_format", False) else API_STYLE_LLAMA_CPP


async def _one_completion_async(
    client: httpx.AsyncClient,
    base_url: str,
    prompt_or_messages: Any,
    cfg: dict[str, Any],
    request_id: int,
) -> dict[str, Any]:
    """Duenne Huelle um die gemeinsame Logik in ``http_bench``."""
    return await one_completion_async(
        client, base_url, prompt_or_messages, cfg, request_id, api_style=api_style_for(cfg)
    )


def slo_from_config(cfg: dict[str, Any]) -> SloProfile:
    raw = cfg.get("slo")
    if not isinstance(raw, dict):
        return SloProfile()
    return SloProfile(
        ttft_s_max=raw.get("ttft_s_max"),
        tpot_s_max=raw.get("tpot_s_max"),
        e2e_s_max=raw.get("e2e_s_max"),
        success_rate_min=raw.get("success_rate_min"),
    )


class _CachedTokenizer:
    """Bounded per-run cache around a TokenizerAdapter for repeated prompts."""

    def __init__(self, inner: TokenizerAdapter, max_entries: int = 512) -> None:
        self._inner = inner
        self._max_entries = max_entries
        self.name = inner.name
        self.version = inner.version
        self.model_specific = inner.model_specific
        self._cache: dict[tuple[str, bool], int] = {}

    def count(self, text: str, add_special: bool = False) -> int:
        key = (text, add_special)
        if key in self._cache:
            return self._cache[key]
        value = self._inner.count(text, add_special)
        if len(self._cache) < self._max_entries:
            self._cache[key] = value
        return value


def _extract_prompt_and_requested(item: Any) -> tuple[Any, str | None, int | None]:
    if isinstance(item, dict):
        if "prompt" in item:
            req = item.get("input_tokens", item.get("requested_tokens"))
            req_int = int(req) if isinstance(req, int) and not isinstance(req, bool) else None
            return item["prompt"], str(item["prompt"]), req_int
        if "messages" in item:
            req = item.get("input_tokens", item.get("requested_tokens"))
            req_int = int(req) if isinstance(req, int) and not isinstance(req, bool) else None
            return item["messages"], None, req_int
    if isinstance(item, str):
        return item, item, None
    return item, None, None


def _trace_from_result(
    request_id: str,
    res: dict[str, Any],
    *,
    scheduled_at: float | None = None,
    warmup: bool = False,
) -> RequestTrace:
    raw_tokens = res.get("output_tokens")
    output_tokens = (
        int(raw_tokens)
        if res.get("ok") and isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) and raw_tokens >= 0
        else None
    )
    raw_times = res.get("token_times")
    token_times = tuple(float(t) for t in raw_times) if isinstance(raw_times, list) and raw_times else None
    return RequestTrace(
        request_id=request_id,
        scheduled_at=scheduled_at,
        sent_at=res.get("sent_at"),
        first_byte_at=res.get("first_byte_at"),
        first_token_at=res.get("first_token_at"),
        last_token_at=res.get("last_token_at"),
        completed_at=res.get("completed_at"),
        error_at=res.get("error_at"),
        output_tokens=output_tokens,
        token_times=token_times,
        success=bool(res.get("ok")),
        aborted=bool(res.get("aborted", False)),
        attempt=1,
        warmup=warmup,
    )


def _summarize_calibration(
    records: list[dict[str, Any]],
    tokenizer: TokenizerAdapter | None,
    tokenizer_error: str | None,
) -> dict[str, Any]:
    summary = summarize_records(records)
    if tokenizer is not None:
        summary["tokenizer"] = {
            "name": tokenizer.name,
            "version": tokenizer.version,
            "model_specific": tokenizer.model_specific,
        }
    else:
        summary["tokenizer"] = None
        summary["reason"] = tokenizer_error or REASON_NO_TOKENIZER
    if records:
        summary["sample_record"] = records[0]
    return summary


def _build_level_summary(
    *,
    concurrency: int,
    requests_n: int,
    dispatched_results: list[dict[str, Any]],
    missed_arrivals: int,
    wall: float,
    traces: list[RequestTrace],
    slo: SloProfile,
    scheduling: dict[str, Any],
    calibration: dict[str, Any],
    rate_rps: float | None = None,
) -> dict[str, Any]:
    ok = [x for x in dispatched_results if x.get("ok")]
    failed_count = len(dispatched_results) - len(ok)
    total_tokens = sum(int(x.get("output_tokens") or 0) for x in ok)
    ttfts = [float(x["ttft_seconds"]) for x in ok if x.get("ttft_seconds") is not None]
    request_tps = [float(x["request_tps"]) for x in ok if x.get("request_tps") is not None]
    short = [x for x in ok if int(x.get("output_tokens") or 0) < int(x.get("requested_tokens") or 0)]

    level: dict[str, Any] = {
        "concurrency": concurrency,
        "requests": requests_n,
        "successful": len(ok),
        "failed": failed_count,
        "missed_arrivals": missed_arrivals,
        "wall_seconds": wall,
        "total_output_tokens": total_tokens,
        "system_tps": (total_tokens / wall) if wall > 0 else 0.0,
        "avg_interactivity_tps": statistics.fmean(request_tps) if request_tps else None,
        "ttft_p50_seconds": percentile(ttfts, 0.50),
        "ttft_p95_seconds": percentile(ttfts, 0.95),
        "short_responses": len(short),
        "request_metrics": summarize_request_metrics(traces, slo, window_s=wall),
        "scheduling": scheduling,
        "token_calibration": calibration,
        "request_details": dispatched_results,
    }
    if rate_rps is not None:
        level["rate_rps"] = rate_rps
    if short:
        level["note"] = (
            f"{len(short)} von {len(ok)} Antworten waren kuerzer als angefordert. "
            "Ohne ignore_eos sind die Tokenzahlen zwischen Laeufen nicht vergleichbar."
        )
    return level


async def _run_level_async(
    base_url: str,
    cfg: dict[str, Any],
    concurrency: int,
    count: int,
    datasets: list[Any] | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(cfg.get("seed"))
    plan = build_plan("closed_loop", count, concurrency=concurrency, seed=cfg.get("seed"))
    async with httpx.AsyncClient(headers=auth_headers(cfg)) as client:

        async def _send(index: int, _scheduled_at: float | None) -> dict[str, Any]:
            item = rng.choice(datasets) if datasets else str(cfg["prompt"])
            payload_item, _text, _req = _extract_prompt_and_requested(item)
            return await _one_completion_async(client, base_url, payload_item, cfg, index)

        schedule_result = await run_plan(plan, _send)
    return [a.result for a in schedule_result.arrivals if isinstance(a.result, dict)]


async def _run_endpoint_load_async(
    base_url: str,
    cfg: dict[str, Any],
    telemetry_interval: float,
    out_dir: Path,
    target_pid: int | None = None,
    target_pids: list[int] | None = None,
) -> dict[str, Any]:
    load_mode = str(cfg.get("load_mode") or "closed_loop")
    levels_cfg = [int(x) for x in cfg["concurrency"]]
    warmup_n = int(cfg.get("warmup_requests", 0) or 0)
    warmup_info: dict[str, Any] = {"requests": warmup_n}
    slo = slo_from_config(cfg)
    raw_tokenizer, tokenizer_error = resolve_tokenizer_from_config(
        cfg,
        base_url=base_url,
        api_style=api_style_for(cfg),
        headers=auth_headers(cfg),
    )
    tokenizer = _CachedTokenizer(raw_tokenizer) if raw_tokenizer is not None else None
    add_special = bool(cfg.get("tokenizer_add_special", False))
    allowed_overhead = int(cfg.get("allowed_special_overhead", 0) or 0)

    datasets = None
    if cfg.get("dataset_path"):
        try:
            dataset_path = Path(cfg["dataset_path"])
            datasets = []
            with dataset_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        datasets.append(json.loads(line))
        except Exception as e:
            raise ValueError(
                f"Fehler beim Laden des Datensatzes {cfg['dataset_path']}: {e}"
            ) from e

    warmup_traces: list[RequestTrace] = []
    if warmup_n > 0:
        w_started = time.perf_counter()
        w_results = await _run_level_async(base_url, cfg, 1, warmup_n, datasets=datasets)
        warmup_traces = [
            _trace_from_result(f"warmup-{idx}", item, warmup=True)
            for idx, item in enumerate(w_results)
        ]
        warmup_info.update({
            "duration_seconds": time.perf_counter() - w_started,
            "successful": sum(1 for x in w_results if x["ok"]),
            "discarded": True,
        })

    monitor = ResourceMonitor(telemetry_interval)
    monitor.start()
    owned_pids = [pid for pid in (target_pids or []) if pid]
    if target_pid:
        owned_pids.append(target_pid)
    if owned_pids:
        monitor.set_target_pids(list(dict.fromkeys(owned_pids)))

    all_levels: list[dict[str, Any]] = []
    measured_traces: list[RequestTrace] = []
    all_calibrations: list[dict[str, Any]] = []
    traces_truncated = False
    trace_replay_info: dict[str, Any] | None = None
    measured_wall_total = 0.0
    total_started = time.perf_counter()
    rng = random.Random(cfg.get("seed"))

    def _record_calibration(req_tokens: int | None, prompt_text: str | None, consumed: Any) -> dict[str, Any]:
        return calibration_record(
            requested_tokens=req_tokens,
            consumed_tokens=consumed,
            text=prompt_text,
            tokenizer=tokenizer,
            allowed_overhead=allowed_overhead,
            add_special=add_special,
        )

    def _make_sender(
        client: httpx.AsyncClient,
        prompts_by_index: dict[int, tuple[str | None, int | None]],
    ):
        async def _send(index: int, _scheduled_at: float | None) -> dict[str, Any]:
            item = rng.choice(datasets) if datasets else str(cfg["prompt"])
            payload_item, prompt_text, req_tokens = _extract_prompt_and_requested(item)
            prompts_by_index[index] = (prompt_text, req_tokens)
            return await _one_completion_async(client, base_url, payload_item, cfg, index)

        return _send

    if load_mode == "closed_loop":
        for concurrency in levels_cfg:
            requests_n = max(int(cfg["requests_per_level"]), concurrency)
            plan = build_plan("closed_loop", requests_n, concurrency=concurrency, seed=cfg.get("seed"))
            prompts_by_index: dict[int, tuple[str | None, int | None]] = {}
            async with httpx.AsyncClient(headers=auth_headers(cfg)) as client:
                level_started = time.perf_counter()
                schedule_result = await run_plan(plan, _make_sender(client, prompts_by_index))
                wall = time.perf_counter() - level_started

            measured_wall_total += wall
            dispatched: list[dict[str, Any]] = []
            level_traces: list[RequestTrace] = []
            level_cals: list[dict[str, Any]] = []
            for arrival in schedule_result.arrivals:
                res = arrival.result if isinstance(arrival.result, dict) else {
                    "request_id": arrival.index,
                    "ok": False,
                    "aborted": False,
                    "error": arrival.error or arrival.status,
                    "duration_seconds": 0.0,
                    "ttft_seconds": None,
                    "output_tokens": 0,
                    "requested_tokens": int(cfg.get("max_tokens", 0)),
                    "prompt_tokens": None,
                    "output_chars": 0,
                    "request_tps": 0.0,
                    "server_timings": {},
                    "usage": {},
                }
                dispatched.append(res)
                level_traces.append(_trace_from_result(f"c{concurrency}-{arrival.index}", res))
                p_text, req_tok = prompts_by_index.get(arrival.index, (None, None))
                level_cals.append(_record_calibration(req_tok, p_text, res.get("prompt_tokens")))

            measured_traces.extend(level_traces)
            all_calibrations.extend(level_cals)
            all_levels.append(
                _build_level_summary(
                    concurrency=concurrency,
                    requests_n=requests_n,
                    dispatched_results=dispatched,
                    missed_arrivals=schedule_result.missed,
                    wall=wall,
                    traces=level_traces,
                    slo=slo,
                    scheduling=schedule_result.summary(),
                    calibration=_summarize_calibration(level_cals, tokenizer, tokenizer_error),
                )
            )
            await asyncio.sleep(1)

    elif load_mode in ("constant_rate", "poisson"):
        rates = [float(r) for r in (cfg.get("arrival_rates_rps") or [])]
        requests_n = int(cfg.get("requests_per_rate") or cfg.get("requests_per_level") or 8)
        max_conc = int(cfg.get("max_concurrency") or cfg.get("parallel_slots") or max(levels_cfg))
        max_queue = int(cfg.get("max_queue", 0) or 0)
        saturation_lag_s = float(cfg.get("saturation_lag_s", 0.05))
        seed = int(cfg.get("seed", 42)) if cfg.get("seed") is not None else 42

        for rate_rps in rates:
            plan = build_plan(load_mode, requests_n, rate_rps=rate_rps, seed=seed)
            prompts_by_index = {}
            async with httpx.AsyncClient(headers=auth_headers(cfg)) as client:
                run_clock = MonotonicClock()
                run_origin = run_clock.now()
                level_started = time.perf_counter()
                schedule_result = await run_plan(
                    plan,
                    _make_sender(client, prompts_by_index),
                    clock=run_clock,
                    max_concurrency=max_conc,
                    max_queue=max_queue,
                    saturation_lag_s=saturation_lag_s,
                )
                wall = time.perf_counter() - level_started

            measured_wall_total += wall
            dispatched = []
            level_traces = []
            level_cals = []
            for arrival in schedule_result.arrivals:
                if arrival.status == "missed":
                    # Generator overload must not be miscounted as an engine failure.
                    continue
                res = arrival.result if isinstance(arrival.result, dict) else {
                    "request_id": arrival.index,
                    "ok": False,
                    "aborted": False,
                    "error": arrival.error or arrival.status,
                    "duration_seconds": 0.0,
                    "ttft_seconds": None,
                    "output_tokens": 0,
                    "requested_tokens": int(cfg.get("max_tokens", 0)),
                    "prompt_tokens": None,
                    "output_chars": 0,
                    "request_tps": 0.0,
                    "server_timings": {},
                    "usage": {},
                }
                dispatched.append(res)
                scheduled_abs = (run_origin + arrival.scheduled_at) if arrival.scheduled_at is not None else None
                level_traces.append(
                    _trace_from_result(f"r{rate_rps}-{arrival.index}", res, scheduled_at=scheduled_abs)
                )
                p_text, req_tok = prompts_by_index.get(arrival.index, (None, None))
                level_cals.append(_record_calibration(req_tok, p_text, res.get("prompt_tokens")))

            measured_traces.extend(level_traces)
            all_calibrations.extend(level_cals)
            all_levels.append(
                _build_level_summary(
                    concurrency=max_conc,
                    requests_n=requests_n,
                    dispatched_results=dispatched,
                    missed_arrivals=schedule_result.missed,
                    wall=wall,
                    traces=level_traces,
                    slo=slo,
                    scheduling=schedule_result.summary(),
                    calibration=_summarize_calibration(level_cals, tokenizer, tokenizer_error),
                    rate_rps=rate_rps,
                )
            )
            await asyncio.sleep(1)

    elif load_mode == "trace_replay":
        raw_trace_path = str(cfg.get("trace_path") or "")
        trace_path = Path(raw_trace_path)
        if not trace_path.is_absolute() and cfg.get("_config_dir"):
            trace_path = Path(str(cfg["_config_dir"])) / trace_path
        manifest = build_manifest(trace_path)
        max_conc = int(cfg.get("max_concurrency") or cfg.get("parallel_slots") or max(levels_cfg))
        max_queue = int(cfg.get("max_queue", 0) or 0)
        tolerance_s = float(cfg.get("trace_tolerance_s", 0.05))
        request_timeout_s = float(cfg.get("timeout_seconds", 600))

        dispatched = []
        level_traces = []
        level_cals = []
        replay_clock = MonotonicClock()
        replay_origin = replay_clock.now()
        results_by_index: dict[int, tuple[dict[str, Any], str | None, int | None]] = {}

        def _on_replay_result(rr) -> None:
            nonlocal traces_truncated
            stored = results_by_index.pop(rr.entry.index, None)
            if rr.outcome == "missed":
                return
            if stored is None:
                res = {
                    "request_id": rr.entry.index,
                    "ok": False,
                    "aborted": rr.outcome == "cancelled",
                    "error": rr.detail or rr.outcome,
                    "duration_seconds": (
                        (rr.finished_at - rr.sent_at)
                        if rr.finished_at is not None and rr.sent_at is not None
                        else 0.0
                    ),
                    "ttft_seconds": None,
                    "output_tokens": 0,
                    "requested_tokens": int(rr.entry.output_tokens or cfg.get("max_tokens", 0)),
                    "prompt_tokens": None,
                    "output_chars": 0,
                    "request_tps": 0.0,
                    "server_timings": {},
                    "usage": {},
                    "sent_at": (replay_origin + rr.sent_at) if rr.sent_at is not None else None,
                    "completed_at": None,
                    "error_at": (replay_origin + rr.finished_at) if rr.finished_at is not None else None,
                }
                p_text, req_tok = None, rr.entry.input_tokens
            else:
                res, p_text, req_tok = stored
                if rr.outcome != "completed":
                    res = dict(res)
                    res["ok"] = False
                    res["aborted"] = rr.outcome == "cancelled"
                    res["error"] = rr.detail or rr.outcome
                    res["completed_at"] = None
                    res["error_at"] = (replay_origin + rr.finished_at) if rr.finished_at is not None else None

            if len(dispatched) < MAX_IN_MEMORY_TRACES:
                dispatched.append(res)
                level_traces.append(
                    _trace_from_result(
                        rr.entry.request_id or str(rr.entry.index),
                        res,
                        scheduled_at=replay_origin + rr.entry.offset_s,
                    )
                )
                level_cals.append(_record_calibration(req_tok, p_text, res.get("prompt_tokens")))
            else:
                traces_truncated = True

        async with httpx.AsyncClient(headers=auth_headers(cfg)) as client:

            async def _send_trace_entry(entry: TraceEntry) -> dict[str, Any]:
                req_cfg = dict(cfg)
                if entry.output_tokens is not None:
                    req_cfg["max_tokens"] = int(entry.output_tokens)
                prompt_text: str | None
                if entry.input_tokens is not None:
                    prompt_text = build_filler_prompt(int(entry.input_tokens), f"[trace#{entry.index}]")
                    payload_item: Any = prompt_text
                else:
                    item = rng.choice(datasets) if datasets else str(cfg["prompt"])
                    payload_item, prompt_text, _req = _extract_prompt_and_requested(item)
                res = await _one_completion_async(client, base_url, payload_item, req_cfg, entry.index)
                if not res.get("ok"):
                    results_by_index[entry.index] = (res, prompt_text, entry.input_tokens)
                    raise RuntimeError(str(res.get("error") or "request failed"))
                results_by_index[entry.index] = (res, prompt_text, entry.input_tokens)
                return res

            send_fn: Callable[[TraceEntry], Awaitable[Any]] = _send_trace_entry
            if isinstance(cfg.get("trace_faults"), dict) and cfg["trace_faults"]:
                fault_plan = FaultPlan(seed=int(cfg.get("seed", 42)), rates=cfg["trace_faults"])
                send_fn = inject_faults(_send_trace_entry, fault_plan, replay_clock)

            level_started = time.perf_counter()
            stats = await replay_trace(
                iter_trace(trace_path),
                send_fn,
                clock=replay_clock,
                max_concurrency=max_conc,
                max_queue=max_queue,
                request_timeout_s=request_timeout_s,
                tolerance_s=tolerance_s,
                on_result=_on_replay_result,
                provenance={"manifest": manifest},
            )
            wall = time.perf_counter() - level_started

        measured_wall_total += wall
        measured_traces.extend(level_traces)
        all_calibrations.extend(level_cals)
        replay_summary = stats.summary()
        trace_replay_info = {"manifest": manifest, "stats": replay_summary}
        all_levels.append(
            _build_level_summary(
                concurrency=max_conc,
                requests_n=stats.scheduled,
                dispatched_results=dispatched,
                missed_arrivals=stats.missed,
                wall=wall,
                traces=level_traces,
                slo=slo,
                scheduling=replay_summary,
                calibration=_summarize_calibration(level_cals, tokenizer, tokenizer_error),
            )
        )

    telemetry = monitor.stop()
    overall_metrics = summarize_request_metrics(
        [*warmup_traces, *measured_traces],
        slo,
        window_s=measured_wall_total,
    )
    if traces_truncated:
        overall_metrics["traces_truncated"] = True

    overall_scheduling = {
        "load_mode": load_mode,
        "seed": cfg.get("seed"),
        "missed_arrivals": sum(int(lv.get("missed_arrivals", 0)) for lv in all_levels),
        "generator_saturated": any(
            bool((lv.get("scheduling") or {}).get("generator_saturated")) for lv in all_levels
        ),
        "saturation_reasons": sorted({
            reason
            for lv in all_levels
            for reason in ((lv.get("scheduling") or {}).get("saturation_reasons") or [])
        }),
        "max_dispatch_lag_s": max(
            (float((lv.get("scheduling") or {}).get("max_dispatch_lag_s", 0.0)) for lv in all_levels),
            default=0.0,
        ),
        "max_queue_wait_s": max(
            (float((lv.get("scheduling") or {}).get("max_queue_wait_s", 0.0)) for lv in all_levels),
            default=0.0,
        ),
    }

    result: dict[str, Any] = {
        "status": "ok",
        "started_at": utc_now_iso(),
        "duration_seconds": time.perf_counter() - total_started,
        "base_url": base_url,
        "load_mode": load_mode,
        "warmup": warmup_info,
        "settings": {
            "max_tokens": cfg.get("max_tokens"),
            "temperature": cfg.get("temperature"),
            "seed": cfg.get("seed"),
            "ignore_eos": cfg.get("ignore_eos"),
            "requests_per_level": cfg.get("requests_per_level"),
            "context_size": cfg.get("context_size"),
            "parallel_slots": cfg.get("parallel_slots"),
            "load_mode": load_mode,
            "arrival_rates_rps": cfg.get("arrival_rates_rps"),
            "slo": slo.as_dict(),
            "tokenizer_path": cfg.get("tokenizer_path"),
        },
        "levels": all_levels,
        "request_metrics": overall_metrics,
        "scheduling": overall_scheduling,
        "token_calibration": _summarize_calibration(all_calibrations, tokenizer, tokenizer_error),
        "telemetry": telemetry,
    }
    if trace_replay_info is not None:
        result["trace_replay"] = trace_replay_info

    write_json(out_dir / "endpoint_load.json", result)

    light = dict(result)
    light["telemetry"] = strip_samples(telemetry)
    light["levels"] = [{k: v for k, v in lv.items() if k != "request_details"} for lv in all_levels]
    light["details_stored_in"] = "endpoint_load.json"
    return light


def run_endpoint_load(
    base_url: str,
    cfg: dict[str, Any],
    telemetry_interval: float,
    out_dir: Path,
    target_pid: int | None = None,
    target_pids: list[int] | None = None,
) -> dict[str, Any]:
    """Synchronous wrapper to run the async load test."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            _run_endpoint_load_async(
                base_url, cfg, telemetry_interval, out_dir, target_pid, target_pids
            )
        )

    return loop.run_until_complete(
        _run_endpoint_load_async(
            base_url, cfg, telemetry_interval, out_dir, target_pid, target_pids
        )
    )
