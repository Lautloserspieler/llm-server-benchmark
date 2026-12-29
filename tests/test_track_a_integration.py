"""End-to-end integration tests for Track A (metrics, calibration, scheduler, replay, reports, compare)."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import httpx
import pytest

from llmbench.cli import build_parser, main
from llmbench.compare import check_consistency, compare_summaries
from llmbench.config import DEFAULT_CONFIG, deep_merge, validate_config
from llmbench.endpoint import run_endpoint_load
from llmbench.report import generate_run_html
from llmbench.runner import _write_endpoint_csv
from llmbench.terminal_report import print_run_report
from rich.console import Console


def _fake_endpoint_transport(tokens_per_request: int = 4, prompt_tokens: int = 8):
    def _handler(_request: httpx.Request) -> httpx.Response:
        lines = [
            "data: " + json.dumps({"tokens": [i], "content": "x"})
            for i in range(tokens_per_request)
        ]
        lines.append(
            "data: "
            + json.dumps(
                {
                    "tokens": [],
                    "content": "",
                    "timings": {"predicted_n": tokens_per_request, "prompt_n": prompt_tokens},
                }
            )
        )
        return httpx.Response(200, text="\n".join(lines) + "\n")

    return httpx.MockTransport(_handler)


@pytest.fixture
def patched_endpoint_client(monkeypatch):
    transport = _fake_endpoint_transport()

    class _Client(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr("llmbench.endpoint.httpx.AsyncClient", _Client)
    monkeypatch.setattr("llmbench.endpoint.ResourceMonitor.start", lambda _self: None)
    monkeypatch.setattr("llmbench.endpoint.ResourceMonitor.stop", lambda _self: {"sample_count": 0})


def _base_ep_cfg(**overrides):
    cfg = deep_merge(
        DEFAULT_CONFIG["endpoint"],
        {
            "enabled": True,
            "concurrency": [2],
            "requests_per_level": 4,
            "warmup_requests": 1,
            "max_tokens": 4,
            "prompt": "hello world",
            "slo": {
                "ttft_s_max": 5.0,
                "tpot_s_max": 2.0,
                "e2e_s_max": 10.0,
                "success_rate_min": 0.9,
            },
        },
    )
    cfg.update(overrides)
    return cfg


def test_config_validation_for_track_a_modes():
    cfg = deep_merge(
        DEFAULT_CONFIG,
        {
            "endpoint": {"load_mode": "poisson", "arrival_rates_rps": []},
            "models": [{"name": "M", "path": "m.gguf", "profiles": [{"name": "GPU", "gpu_layers": -1}]}],
        },
    )
    errors = validate_config(cfg)
    assert any("arrival_rates_rps" in e for e in errors)

    cfg["endpoint"]["load_mode"] = "trace_replay"
    errors = validate_config(cfg)
    assert any("trace_path" in e for e in errors)

    cfg["endpoint"]["trace_path"] = "trace.jsonl"
    assert validate_config(cfg) == []


@pytest.mark.usefixtures("patched_endpoint_client")
def test_endpoint_closed_loop_produces_request_metrics_slo_goodput_and_calibration(
    monkeypatch, tmp_path: Path
):
    class _FakeEncoding:
        def __init__(self, n: int):
            self.ids = list(range(n))

    class _FakeTokenizer:
        @classmethod
        def from_file(cls, _path):
            return cls()

        def encode(self, _text, add_special_tokens=False):  # noqa: ARG002
            return _FakeEncoding(8)

    mod = types.ModuleType("tokenizers")
    mod.Tokenizer = _FakeTokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", mod)
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text("{}", encoding="utf-8")

    cfg = _base_ep_cfg(tokenizer_path=str(tok_path))
    light = run_endpoint_load("http://testserver", cfg, 0.5, tmp_path)

    assert light["status"] == "ok"
    assert light["load_mode"] == "closed_loop"
    rm = light["request_metrics"]
    assert rm["requests"]["measured"] == 4
    assert rm["requests"]["warmup_excluded"] == 1
    assert rm["requests"]["slo_pass"] == 4
    assert rm["goodput"]["output_tokens_per_s"] > 0
    assert rm["latency"]["ttft_s"]["p95"] is not None
    assert rm["latency"]["tpot_s"]["p95"] is not None
    assert rm["latency"]["e2e_s"]["p95"] is not None
    assert light["token_calibration"]["verified"] is True
    assert light["token_calibration"]["states"] == {"exact": 4}
    assert (tmp_path / "endpoint_load.json").exists()


def test_endpoint_poisson_and_constant_rate_are_reproducible_and_flag_saturation(
    monkeypatch, tmp_path: Path,
):
    import asyncio
    import time

    async def _slow_completion(_client, _base_url, _prompt, _cfg, request_id, **_kwargs):
        started = time.perf_counter()
        await asyncio.sleep(0.03)
        now = time.perf_counter()
        return {
            "request_id": request_id,
            "ok": True,
            "aborted": False,
            "error": None,
            "duration_seconds": now - started,
            "ttft_seconds": 0.01,
            "output_tokens": 4,
            "requested_tokens": 4,
            "prompt_tokens": 8,
            "output_chars": 4,
            "request_tps": 100.0,
            "server_timings": {},
            "usage": {},
            "sent_at": started,
            "first_byte_at": started + 0.01,
            "first_token_at": started + 0.01,
            "last_token_at": now,
            "completed_at": now,
            "error_at": None,
        }

    monkeypatch.setattr("llmbench.endpoint.one_completion_async", _slow_completion)
    monkeypatch.setattr("llmbench.endpoint.ResourceMonitor.start", lambda _self: None)
    monkeypatch.setattr("llmbench.endpoint.ResourceMonitor.stop", lambda _self: {"sample_count": 0})

    cfg = _base_ep_cfg(
        load_mode="poisson",
        arrival_rates_rps=[500.0],
        requests_per_rate=6,
        max_concurrency=1,
        max_queue=0,
        seed=123,
    )
    res = run_endpoint_load("http://testserver", cfg, 0.5, tmp_path)
    assert res["load_mode"] == "poisson"
    assert res["scheduling"]["seed"] == 123
    lv = res["levels"][0]
    assert lv["rate_rps"] == 500.0
    assert lv["requests"] == 6
    assert lv["missed_arrivals"] >= 1
    assert lv["scheduling"]["generator_saturated"] is True
    assert "arrivals_missed" in lv["scheduling"]["saturation_reasons"]
    # Missed arrivals are NOT counted as engine failures in request_metrics
    assert lv["failed"] == 0


@pytest.mark.usefixtures("patched_endpoint_client")
def test_endpoint_trace_replay_with_fault_injection_and_manifest(
    tmp_path: Path,
):
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        "\n".join(
            [
                json.dumps({"offset_s": 0.0, "input_tokens": 8, "output_tokens": 4, "id": "r0"}),
                json.dumps({"offset_s": 0.01, "input_tokens": 8, "output_tokens": 4, "id": "r1"}),
                json.dumps({"offset_s": 0.02, "input_tokens": 8, "output_tokens": 4, "id": "r2"}),
                json.dumps({"offset_s": 0.03, "input_tokens": 8, "output_tokens": 4, "id": "r3"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg = _base_ep_cfg(
        load_mode="trace_replay",
        trace_path=str(trace_file),
        max_concurrency=4,
        max_queue=4,
        seed=7,
        trace_faults={"http_429": 0.5},
    )
    res = run_endpoint_load("http://testserver", cfg, 0.5, tmp_path)
    replay = res["trace_replay"]
    assert replay["manifest"]["entries"] == 4
    assert len(replay["manifest"]["sha256"]) == 64
    assert replay["stats"]["all_accounted"] is True
    assert replay["stats"]["scheduled"] == 4
    assert replay["stats"]["errors"].get("http_429", 0) >= 1


def _summary_with_endpoint(
    server: str,
    *,
    load_mode: str = "closed_loop",
    system_tps: float = 100.0,
    goodput_tps: float = 90.0,
    saturated: bool = False,
    slo: dict | None = None,
    verified: bool = True,
) -> dict:
    slo_dict = slo or {"ttft_s_max": 1.0, "tpot_s_max": 0.1, "e2e_s_max": 10.0, "success_rate_min": 0.99}
    rm = {
        "schema_version": 1,
        "slo": slo_dict,
        "window_s": 1.0,
        "requests": {
            "measured": 4,
            "succeeded": 4,
            "failed": 0,
            "aborted": 0,
            "retries": 0,
            "warmup_excluded": 1,
            "slo_pass": 4,
            "slo_fail": 0,
            "slo_unverifiable": 0,
        },
        "latency": {
            "ttft_s": {"count": 4, "p50": 0.05, "p95": 0.08, "p99": 0.09, "mean": 0.06},
            "tpot_s": {"count": 4, "p50": 0.01, "p95": 0.02, "p99": 0.025, "mean": 0.012},
            "e2e_s": {"count": 4, "p50": 0.2, "p95": 0.3, "p99": 0.32, "mean": 0.22},
        },
        "throughput": {"total_output_tokens_per_s": system_tps, "total_requests_per_s": 4.0},
        "goodput": {"requests_per_s": 4.0, "output_tokens_per_s": goodput_tps, "denominator": "measurement_window_s"},
    }
    return {
        "schema_version": 2,
        "llmbench_version": "1.7.1",
        "server_name": server,
        "hardware_target": "both",
        "config_fingerprint": "fp123",
        "tools": {"llama_cpp_build_ids": ["b1/1"], "llama_bench": {"binary": {"sha256": "a" * 64}}},
        "hardware": {"cpu": {"name": "CPU"}, "memory": {"total_bytes": 8 * 1024**3}, "gpus": []},
        "models": [
            {
                "model": {"name": "M", "sha256": "b" * 64},
                "profiles": [
                    {
                        "name": "GPU",
                        "settings": {"gpu_layers": -1},
                        "benchmarks": {
                            "generation": {
                                "kind": "generation",
                                "status": "ok",
                                "rows": [{"n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 50.0}],
                            }
                        },
                    }
                ],
                "endpoint": {
                    "status": "ok",
                    "profile": "GPU",
                    "load_mode": load_mode,
                    "warmup": {"requests": 1, "discarded": True},
                    "settings": {"max_tokens": 64, "seed": 42, "ignore_eos": True, "load_mode": load_mode, "slo": slo_dict},
                    "request_metrics": rm,
                    "scheduling": {
                        "load_mode": load_mode,
                        "missed_arrivals": 1 if saturated else 0,
                        "generator_saturated": saturated,
                        "saturation_reasons": ["arrivals_missed"] if saturated else [],
                        "max_dispatch_lag_s": 0.1 if saturated else 0.002,
                    },
                    "token_calibration": {
                        "records": 4,
                        "states": {"exact": 4} if verified else {"unverified": 4},
                        "verified": verified,
                        "tokenizer": {"name": "tok", "version": "1", "model_specific": True} if verified else None,
                    },
                    "levels": [
                        {
                            "concurrency": 2,
                            "rate_rps": 4.0 if load_mode != "closed_loop" else None,
                            "requests": 4,
                            "successful": 4,
                            "failed": 0,
                            "missed_arrivals": 1 if saturated else 0,
                            "system_tps": system_tps,
                            "avg_interactivity_tps": system_tps / 2.0,
                            "ttft_p50_seconds": 0.05,
                            "ttft_p95_seconds": 0.08,
                            "request_metrics": rm,
                            "scheduling": {"generator_saturated": saturated, "max_dispatch_lag_s": 0.002},
                        }
                    ],
                },
            }
        ],
    }


def test_reports_and_csv_render_track_a_metrics(tmp_path: Path):
    summary = _summary_with_endpoint("SRV-A", load_mode="poisson", saturated=True)
    html_path = tmp_path / "report.html"
    generate_run_html(summary, html_path)
    html = html_path.read_text(encoding="utf-8")
    assert "Goodput TPS" in html
    assert "TPOT P95 ms" in html
    assert "Lastgenerator gesaettigt" in html
    assert "verifiziert" in html

    csv_path = tmp_path / "endpoint_load.csv"
    _write_endpoint_csv(csv_path, summary)
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
    assert len(rows) == 1
    assert rows[0]["load_mode"] == "poisson"
    assert rows[0]["token_goodput_tps"] == "90.0"
    assert rows[0]["generator_saturated"] == "True"
    assert rows[0]["calibration_state"] == "exact"

    console = Console(record=True, width=140)
    print_run_report(summary, console)
    text = console.export_text()
    assert "Token-Goodput" in text
    assert "Lastgenerator gesaettigt" in text


def test_compare_refuses_ranking_for_non_comparable_or_saturated_endpoints(tmp_path: Path):
    s_a = _summary_with_endpoint("A", load_mode="closed_loop", system_tps=120.0)
    s_b = _summary_with_endpoint("B", load_mode="poisson", system_tps=240.0)
    issues = check_consistency([s_a, s_b])
    assert any(i["topic"] == "Endpoint-Lastprofil" for i in issues)

    out_dir = tmp_path / "cmp1"
    compare_summaries([_write_json(tmp_path / "a.json", s_a), _write_json(tmp_path / "b.json", s_b)], out_dir)
    cmp_data = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    # Non-comparable load modes must NOT rank ep_tps
    assert cmp_data["scores"]["A"]["normalized"]["ep_tps"] is None
    assert cmp_data["scores"]["B"]["normalized"]["ep_tps"] is None

    # Saturated generator on B must also refuse ranking even with matching load_mode
    s_b_sat = _summary_with_endpoint("B", load_mode="closed_loop", system_tps=240.0, saturated=True)
    issues_sat = check_consistency([s_a, s_b_sat])
    assert any("Lastgenerator" in i["topic"] for i in issues_sat)
    out_dir2 = tmp_path / "cmp2"
    compare_summaries([tmp_path / "a.json", _write_json(tmp_path / "bsat.json", s_b_sat)], out_dir2)
    cmp_data2 = json.loads((out_dir2 / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_data2["scores"]["A"]["normalized"]["ep_tps"] is None
    assert cmp_data2["scores"]["B"]["normalized"]["ep_tps"] is None


def test_cli_parses_and_applies_track_a_flags(tmp_path: Path, monkeypatch):
    args = build_parser().parse_args([
        "run",
        "--load-mode", "poisson",
        "--arrival-rates", "1.5", "3.0",
        "--slo-ttft-ms", "500",
        "--slo-tpot-ms", "50",
        "--slo-e2e-s", "10",
        "--slo-success-rate", "0.99",
        "--seed", "99",
    ])
    assert args.load_mode == "poisson"
    assert args.arrival_rates == [1.5, 3.0]
    assert args.slo_ttft_ms == 500.0
    assert args.seed == 99

    cfg_path = tmp_path / "benchmark.yaml"
    cfg_path.write_text(
        "models:\n  - name: M\n    path: m.gguf\n    profiles:\n      - name: GPU\n        gpu_layers: -1\n",
        encoding="utf-8",
    )
    captured = {}

    def _fake_run_suite(cfg, **_kwargs):
        captured["cfg"] = cfg
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return out

    monkeypatch.setattr("llmbench.cli.run_suite", _fake_run_suite)
    rc = main([
        "run",
        "--config", str(cfg_path),
        "--no-performance-mode",
        "--plain",
        "--load-mode", "constant_rate",
        "--arrival-rates", "2.0",
        "--slo-ttft-ms", "1000",
        "--seed", "77",
    ])
    assert rc == 0
    ep = captured["cfg"]["endpoint"]
    assert ep["enabled"] is True
    assert ep["load_mode"] == "constant_rate"
    assert ep["arrival_rates_rps"] == [2.0]
    assert ep["slo"]["ttft_s_max"] == 1.0
    assert ep["seed"] == 77


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
