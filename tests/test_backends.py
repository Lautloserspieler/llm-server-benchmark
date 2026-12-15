from pathlib import Path

import pytest

from llmbench.backends.llama_cpp import LlamaCppBackend


def test_run_benchmark_delegates_to_run_llama_bench(monkeypatch, tmp_path: Path):
    calls = {}

    def _fake_run_llama_bench(exe, model_path, bench_cfg, profile, kind, out_dir, on_progress=None):  # noqa: ARG001
        calls["args"] = (exe, model_path, bench_cfg, profile, kind, out_dir)
        return {"status": "ok"}

    monkeypatch.setattr("llmbench.backends.llama_cpp.run_llama_bench", _fake_run_llama_bench)

    backend = LlamaCppBackend("llama-bench", "llama-server")
    result = backend.run_benchmark("model.gguf", {"name": "GPU"}, "generation", tmp_path, {"repetitions": 1})

    assert result == {"status": "ok"}
    assert calls["args"][0] == "llama-bench"
    assert calls["args"][1] == "model.gguf"
    assert calls["args"][4] == "generation"


def test_run_benchmark_skips_oversized_full_gpu_before_llama_bench(monkeypatch, tmp_path: Path):
    called = False

    def _fake_run_llama_bench(*_args, **_kwargs):
        nonlocal called
        called = True
        return {"status": "ok"}

    monkeypatch.setattr(
        "llmbench.backends.llama_cpp.profile_vram_issue_for_path",
        lambda _model_path, _profile: "model exceeds safe VRAM budget",
    )
    monkeypatch.setattr("llmbench.backends.llama_cpp.run_llama_bench", _fake_run_llama_bench)

    backend = LlamaCppBackend("llama-bench", "llama-server")
    result = backend.run_benchmark(
        "huge.gguf",
        {"name": "Full-GPU", "gpu_layers": -1},
        "generation",
        tmp_path,
        {"repetitions": 1},
    )

    assert called is False
    assert result["status"] == "skipped_capacity"
    assert "VRAM" in result["error"]
    assert result["runtime_adjustments"][0]["effective"] is None


def test_run_benchmark_marks_expected_overload_load_failure_as_capacity_skip(monkeypatch, tmp_path: Path):
    def _capacity(_model_path, profile):
        return None if profile.get("allow_oversized_gpu") else "model exceeds safe VRAM budget"

    monkeypatch.setattr("llmbench.backends.llama_cpp.profile_vram_issue_for_path", _capacity)
    monkeypatch.setattr(
        "llmbench.backends.llama_cpp.run_llama_bench",
        lambda *_args, **_kwargs: {
            "status": "failed",
            "error": "llama-bench endete mit Code 1",
            "error_detail": "llama_bench: error: failed to load model",
        },
    )

    backend = LlamaCppBackend("llama-bench", "llama-server")
    result = backend.run_benchmark(
        "huge.gguf",
        {"name": "Full-GPU", "gpu_layers": -1, "allow_oversized_gpu": True},
        "generation",
        tmp_path,
        {"repetitions": 1},
    )

    assert result["status"] == "skipped_capacity"
    assert result["overload_attempted"] is True
    assert result["overload_original_status"] == "failed"
    assert result["runtime_adjustments"][-1]["effective"] == "attempted_oversized_gpu"
    assert "VRAM" in result["error"]



def test_start_server_delegates_to_start_llama_server(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "llmbench.backends.llama_cpp.start_llama_server",
        lambda _exe, _model_path, _profile, _endpoint_cfg, _bench_cfg, _log_path: ("PROC", "cmd string"),
    )
    backend = LlamaCppBackend("llama-bench", "llama-server")
    proc, cmd = backend.start_server("model.gguf", {}, {}, {}, tmp_path / "log.txt")
    assert proc == "PROC"
    assert cmd == "cmd string"


def test_start_server_rejects_oversized_full_gpu_before_launch(monkeypatch, tmp_path: Path):
    called = False

    def _fake_start(*_args, **_kwargs):
        nonlocal called
        called = True
        return "PROC", "cmd string"

    monkeypatch.setattr(
        "llmbench.backends.llama_cpp.profile_vram_issue_for_path",
        lambda _model_path, _profile: "model exceeds safe VRAM budget",
    )
    monkeypatch.setattr("llmbench.backends.llama_cpp.start_llama_server", _fake_start)

    backend = LlamaCppBackend("llama-bench", "llama-server")
    with pytest.raises(RuntimeError, match="VRAM"):
        backend.start_server(
            "huge.gguf",
            {"name": "Full-GPU", "gpu_layers": -1},
            {},
            {},
            tmp_path / "log.txt",
        )
    assert called is False


def test_stop_server_delegates_to_stop_llama_server(monkeypatch):
    calls = {}
    monkeypatch.setattr("llmbench.backends.llama_cpp.stop_llama_server", lambda proc: calls.setdefault("proc", proc))
    backend = LlamaCppBackend("llama-bench", "llama-server")
    backend.stop_server("PROC")
    assert calls["proc"] == "PROC"


def test_wait_health_delegates_to_wait_health(monkeypatch):
    seen = {}

    def fake_wait_health(_base_url, _timeout_s, _headers=None, proc=None):
        seen["proc"] = proc
        return 1.23

    monkeypatch.setattr("llmbench.backends.llama_cpp.wait_health", fake_wait_health)
    backend = LlamaCppBackend("llama-bench", "llama-server")
    assert backend.wait_health("http://x", 5.0) == 1.23
    # Der Prozess muss durchgereicht werden, sonst bleibt ein Absturz 300 s unbemerkt.
    marker = object()
    backend.wait_health("http://x", 5.0, proc=marker)
    assert seen["proc"] is marker


def test_overload_success_adds_model_specific_vram_overflow_warning(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "llmbench.backends.llama_cpp.profile_vram_issue_for_path",
        lambda _p, profile: None if profile.get("allow_oversized_gpu") else "zu gross",
    )
    monkeypatch.setattr("llmbench.backends.llama_cpp.run_llama_bench", lambda *_a, **_k: {"status": "ok"})
    monkeypatch.setattr(
        "llmbench.backends.llama_cpp.file_fingerprint", lambda *_a, **_k: {"size_bytes": 13 * 1024**3}
    )
    monkeypatch.setattr("llmbench.backends.llama_cpp.current_hardware", lambda: {"gpus": [{"memory.total": 12227}]})

    backend = LlamaCppBackend("llama-bench", "llama-server")
    result = backend.run_benchmark(
        "big.gguf", {"name": "Full-GPU", "gpu_layers": -1, "allow_oversized_gpu": True}, "prompt", tmp_path,
        {"repetitions": 1},
    )

    assert result["vram_overflow"] is True
    overflow = [w for w in result["warnings"] if w.startswith("VRAM-Ueberlauf")]
    assert overflow and "13.00 GiB" in overflow[0] and "11.94 GiB" in overflow[0]


def test_unknown_tokenizer_is_not_reported_as_capacity_failure():
    from llmbench.backends.llama_cpp import _looks_like_capacity_failure

    unknown = {
        "status": "failed",
        "stderr_tail": "llama_model_load: error loading model: error loading model vocabulary: "
        "unknown pre-tokenizer type: 'qwen4'\nllama_model_load_from_file_impl: failed to load model",
    }
    assert not _looks_like_capacity_failure(unknown)
    oom = {"status": "failed", "stderr_tail": "cudaMalloc failed: out of memory\nfailed to load model"}
    assert _looks_like_capacity_failure(oom)
