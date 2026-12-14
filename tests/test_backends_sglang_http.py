"""SGLang-Endpoint-Pfad gegen einen echten lokalen OpenAI-kompatiblen Fake-Server.

Streaming (SSE), Telemetrie-Anbindung und die Kontext-/OOM-Probe laufen ohne
Docker und ohne GPU; der Container wird nur als gestartet markiert.
"""

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from llmbench.backends.sglang import SglangBackend
from llmbench.backends.http_probe import CATEGORY_CONTEXT, CATEGORY_OOM, CATEGORY_SERVER
from llmbench.http_bench import API_STYLE_OPENAI_COMPLETIONS

IMAGE = "lmsysorg/sglang:v1.0.0"


class FakeSglangServer:
    """Minimaler OpenAI-Server: /v1/models, /v1/completions (Stream und Non-Stream)."""

    def __init__(self, *, limit: int | None = None, fail: tuple[int, str] | None = None, token_delay: float = 0.0):
        self.requests: list[dict] = []
        self.auth: list[str | None] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def _send(self, status: int, payload: dict):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                if self.path == "/v1/models":
                    self._send(200, {"data": [{"id": "served-model"}]})
                else:
                    self._send(404, {"error": "not routed"})

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                outer.requests.append(body)
                outer.auth.append(self.headers.get("Authorization"))
                if self.path != "/v1/completions":
                    self._send(404, {"error": "not routed"})
                    return
                prompt_tokens = max(1, len(body.get("prompt", "")) // 4)
                if fail is not None:
                    self._send(fail[0], {"error": {"message": fail[1]}})
                    return
                if limit is not None and prompt_tokens > limit:
                    self._send(
                        422,
                        {
                            "error": f"Input validation error: `inputs` must have less than {limit} tokens. Given: {prompt_tokens}"
                        },
                    )
                    return
                max_tokens = int(body.get("max_tokens", 1))
                if not body.get("stream"):
                    self._send(
                        200,
                        {
                            "choices": [{"text": "ok"}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": 3,
                                "total_tokens": prompt_tokens + 3,
                            },
                        },
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for _ in range(max_tokens):
                    if token_delay:
                        time.sleep(token_delay)
                    chunk = {"choices": [{"text": "x", "index": 0}], "usage": None}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                usage = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": max_tokens,
                        "total_tokens": prompt_tokens + max_tokens,
                    },
                }
                self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def make_server():
    servers: list[FakeSglangServer] = []

    def _make(**kwargs):
        server = FakeSglangServer(**kwargs)
        servers.append(server)
        return server

    yield _make
    for server in servers:
        server.close()


def _started_backend(server: FakeSglangServer, **endpoint_cfg) -> SglangBackend:
    cfg = {"base_url": server.url, "model": "served-model", **endpoint_cfg}
    backend = SglangBackend(IMAGE, endpoint_cfg=cfg)
    backend.container_id = "CONTAINERID"
    backend.target_pid = 4242
    return backend


def _bench_cfg(**overrides):
    cfg = {
        "repetitions": 2,
        "prompt_tokens": [64],
        "generation_tokens": [8],
        "context_depths": [0],
        "long_context_prompt_tokens": 64,
        "long_context_generation_tokens": 8,
        "resource_sample_interval": 0.05,
        "timeout_seconds": 30,
        "seed": 7,
    }
    cfg.update(overrides)
    return cfg


# ----------------------------------------------------------------- Streaming


def test_generation_run_streams_and_records_ttft(make_server, tmp_path: Path):
    server = make_server(token_delay=0.01)
    backend = _started_backend(server)
    result = backend.run_benchmark("/models/M", {"name": "SGLang"}, "generation", tmp_path, _bench_cfg())

    assert result.get("status", "ok") != "failed", result
    assert server.requests and all(r["stream"] is True for r in server.requests)
    assert all("stream_options" in r for r in server.requests)
    rows = result.get("rows") or []
    assert rows and all(row["test"].startswith("tg") and row["backend"] == "sglang" for row in rows)
    raw = json.loads((tmp_path / "raw_generation.json").read_text(encoding="utf-8"))
    assert raw["backend"] == "sglang" and raw["api_style"] == API_STYLE_OPENAI_COMPLETIONS and raw["errors"] == []
    # Streaming: Zeit bis zum ersten Token ist kleiner als die Gesamtdauer; Tokenzahl kommt vom Server.
    for request in raw["requests"]:
        assert request["ok"] and request["output_tokens"] == 8
        assert 0 < request["ttft_seconds"] < request["duration_seconds"]
        assert request["usage"]["completion_tokens"] == 8


def test_prompt_run_requests_a_single_token_and_uses_server_counts(make_server, tmp_path: Path):
    server = make_server()
    backend = _started_backend(server)
    result = backend.run_benchmark("/models/M", {}, "prompt", tmp_path, _bench_cfg())
    assert result.get("status", "ok") != "failed", result
    assert all(r["max_tokens"] == 1 for r in server.requests)
    assert (tmp_path / "prompt.json").exists() or any(tmp_path.iterdir())


def test_api_key_is_sent_as_bearer_header(make_server, tmp_path: Path):
    server = make_server()
    backend = _started_backend(server, api_key="topsecret")
    backend.run_benchmark("/models/M", {}, "prompt", tmp_path, _bench_cfg(repetitions=1))
    assert set(server.auth) == {"Bearer topsecret"}


def test_server_error_during_run_is_a_failed_result_not_a_crash(make_server, tmp_path: Path):
    server = make_server(fail=(503, "Model is overloaded"))
    backend = _started_backend(server)
    result = backend.run_benchmark("/models/M", {}, "prompt", tmp_path, _bench_cfg(repetitions=1))
    assert result["status"] == "failed"


# ----------------------------------------------------------------- Telemetrie


def test_telemetry_is_attached_to_the_container_pid(make_server, tmp_path: Path, monkeypatch):
    seen: dict = {}
    from llmbench import http_bench

    original = http_bench.ResourceMonitor.set_target_pid

    def spy(self, pid):
        seen["pid"] = pid
        return original(self, pid)

    monkeypatch.setattr(http_bench.ResourceMonitor, "set_target_pid", spy)
    backend = _started_backend(make_server())
    result = backend.run_benchmark("/models/M", {}, "prompt", tmp_path, _bench_cfg(repetitions=1))
    assert seen["pid"] == 4242
    assert "telemetry" in result


def test_telemetry_without_pid_still_runs(make_server, tmp_path: Path):
    backend = _started_backend(make_server())
    backend.target_pid = None
    result = backend.run_benchmark("/models/M", {}, "prompt", tmp_path, _bench_cfg(repetitions=1))
    assert result.get("status", "ok") != "failed", result


# ------------------------------------------------------------- Kontext-Probe


def test_probe_context_ok_reports_server_token_count(make_server):
    server = make_server()
    backend = _started_backend(server)
    result = asyncio.run(backend.probe_context(server.url, 2048, backend.endpoint_cfg))
    assert result["ok"] is True and result["http_status"] == 200
    assert result["target_prompt_tokens"] == 2048
    assert result["actual_prompt_tokens"] == len(server.requests[0]["prompt"]) // 4
    assert server.requests[0]["stream"] is False


def test_probe_context_exceeded_is_classified_as_context(make_server):
    server = make_server(limit=500)
    backend = _started_backend(server)
    result = asyncio.run(backend.probe_context(server.url, 4096, backend.endpoint_cfg))
    assert result["ok"] is False and result["failure_category"] == CATEGORY_CONTEXT and result["http_status"] == 422


def test_probe_context_oom_is_classified_as_out_of_memory(make_server):
    server = make_server(fail=(500, "CUDA out of memory. Tried to allocate 4.00 GiB"))
    backend = _started_backend(server)
    result = asyncio.run(backend.probe_context(server.url, 65536, backend.endpoint_cfg))
    assert result["ok"] is False and result["failure_category"] == CATEGORY_OOM


def test_probe_context_generic_server_error_is_not_oom(make_server):
    server = make_server(fail=(503, "Model is overloaded"))
    backend = _started_backend(server)
    result = asyncio.run(backend.probe_context(server.url, 1024, backend.endpoint_cfg))
    assert result["ok"] is False and result["failure_category"] == CATEGORY_SERVER


def test_probe_context_connection_failure_is_reported(make_server):
    server = make_server()
    url = server.url
    server.close()
    backend = SglangBackend(IMAGE, endpoint_cfg={"base_url": url})
    result = asyncio.run(backend.probe_context(url, 256, {"timeout_seconds": 2}))
    assert result["ok"] is False and result.get("failure_category")


def test_prepare_endpoint_config_keeps_openai_completions_style():
    backend = SglangBackend(IMAGE, endpoint_cfg={})
    assert backend.prepare_endpoint_config({"base_url": "x"})["api_style"] == API_STYLE_OPENAI_COMPLETIONS
