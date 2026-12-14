import json
import os
from pathlib import Path

import pytest

from llmbench.cli import build_parser, main


def test_build_parser_run_defaults():
    args = build_parser().parse_args(["run"])
    assert args.cmd == "run"
    assert args.config == "benchmark.yaml"
    assert args.model is None
    assert args.duration is None
    assert args.hardware == "both"
    assert args.skip_endpoint is False
    assert args.plain is False


def test_build_parser_run_accepts_all_options():
    args = build_parser().parse_args([
        "run", "--config", "custom.yaml", "--model", "Qwen", "--duration", "short",
        "--hardware", "cpu", "--skip-endpoint", "--plain",
    ])
    assert args.config == "custom.yaml"
    assert args.model == "Qwen"
    assert args.duration == "short"
    assert args.hardware == "cpu"
    assert args.skip_endpoint is True
    assert args.plain is True


def test_build_parser_run_rejects_invalid_hardware_choice():
    import pytest

    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--hardware", "npu"])


def test_build_parser_run_accepts_ttft_levels():
    args = build_parser().parse_args(["run", "--stress", "--ttft-concurrency", "1", "2", "4"])
    assert args.ttft_concurrency == [1, 2, 4]


def test_build_parser_install_llama_cpp_defaults_and_options():
    args = build_parser().parse_args(["install-llama-cpp"])
    assert args.root == "."
    assert args.llama_dir is None
    assert args.tag is None
    assert args.force is False

    args = build_parser().parse_args([
        "install-llama-cpp", "--root", "/srv/bench", "--llama-dir", "tools/llama.cpp",
        "--tag", "b10604", "--force",
    ])
    assert args.root == "/srv/bench"
    assert args.llama_dir == "tools/llama.cpp"
    assert args.tag == "b10604"
    assert args.force is True


def test_main_install_llama_cpp_calls_ensure_llama_cpp(tmp_path: Path, monkeypatch):
    captured = {}

    def _fake_ensure_llama_cpp(root, llama_dir=None, tag=None, force=False, **_kwargs):
        captured.update(root=root, llama_dir=llama_dir, tag=tag, force=force)
        return {"tag": "bTEST", "backend": "cpu"}

    monkeypatch.setattr("llmbench.llama_cpp_setup.ensure_llama_cpp", _fake_ensure_llama_cpp)
    rc = main(["install-llama-cpp", "--root", str(tmp_path), "--tag", "b10604"])
    assert rc == 0
    assert captured["tag"] == "b10604"
    assert captured["force"] is False


def test_main_install_llama_cpp_reports_failure(tmp_path: Path, capsys):
    def _fail(*_a, **_k):
        raise RuntimeError("kein passendes Paket")

    import llmbench.llama_cpp_setup as lcs

    original = lcs.ensure_llama_cpp
    lcs.ensure_llama_cpp = _fail
    try:
        rc = main(["install-llama-cpp", "--root", str(tmp_path)])
    finally:
        lcs.ensure_llama_cpp = original
    out = capsys.readouterr()
    assert rc == 1
    assert "kein passendes Paket" in out.err


def test_download_parser_accepts_extreme_suite():
    args = build_parser().parse_args(["download", "--suite", "extreme"])
    assert args.cmd == "download"
    assert args.suite == "extreme"




def test_build_parser_select_backend_options():
    args = build_parser().parse_args([
        "select-backend",
        "--root", "/srv/bench",
        "--config", "custom.yaml",
        "--choose-only",
    ])
    assert args.cmd == "select-backend"
    assert args.root == "/srv/bench"
    assert args.config == "custom.yaml"
    assert args.choose_only is True


def test_build_parser_select_models_options():
    args = build_parser().parse_args([
        "select-models",
        "--config", "custom.yaml",
        "--models-dir", "weights",
        "--reuse",
        "--prepare",
    ])
    assert args.cmd == "select-models"
    assert args.config == "custom.yaml"
    assert args.models_dir == "weights"
    assert args.reuse is True
    assert args.prepare is True


def test_main_select_backend_dispatches(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_select(root, config, *, install_missing=True):
        captured.update(root=root, config=config, install_missing=install_missing)
        return 0

    monkeypatch.setattr("llmbench.backend_select.select_backends", fake_select)
    rc = main([
        "select-backend",
        "--root", str(tmp_path),
        "--config", "bench.yaml",
        "--choose-only",
    ])
    assert rc == 0
    assert captured["root"] == tmp_path.resolve()
    assert captured["config"] == "bench.yaml"
    assert captured["install_missing"] is False


def test_main_select_models_dispatches(monkeypatch, tmp_path: Path):
    captured = {}

    def fake_select(config, models_dir, *, force_select=True, prepare_selected=False):
        captured.update(
            config=config,
            models_dir=models_dir,
            force_select=force_select,
            prepare_selected=prepare_selected,
        )
        return []

    monkeypatch.setattr(
        "llmbench.backend_model_select.select_models_for_backend",
        fake_select,
    )
    rc = main([
        "select-models",
        "--config", str(tmp_path / "bench.yaml"),
        "--models-dir", str(tmp_path / "models"),
        "--reuse",
        "--prepare",
    ])
    assert rc == 0
    assert captured["force_select"] is False
    assert captured["prepare_selected"] is True


def test_build_parser_compare_requires_at_least_one_input():
    args = build_parser().parse_args(["compare", "results/A", "results/B", "--strict"])
    assert args.inputs == ["results/A", "results/B"]
    assert args.strict is True


def test_build_parser_rejects_unknown_command():
    import pytest

    with pytest.raises(SystemExit):
        build_parser().parse_args(["not-a-command"])


def test_main_init_writes_example_config(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["init", "--output", "out.yaml"])
    assert rc == 0
    assert (tmp_path / "out.yaml").exists()


def test_main_run_reports_config_errors_and_exits_2(tmp_path: Path, capsys):
    bad_config = tmp_path / "benchmark.yaml"
    bad_config.write_text("benchmark:\n  repetitions: 0\n  prompt_tokens: []\n", encoding="utf-8")

    rc = main(["run", "--config", str(bad_config)])
    out = capsys.readouterr()
    assert rc == 2
    assert "Konfigurationsfehler" in out.err


def test_main_run_passes_hardware_and_memory_bandwidth_choices_to_run_suite(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        "models:\n  - name: M\n    path: model.gguf\n    profiles:\n      - name: GPU\n        gpu_layers: -1\n",
        encoding="utf-8",
    )
    captured = {}

    def _fake_run_suite(_cfg, **kwargs):
        captured.update(kwargs)
        return tmp_path

    monkeypatch.setattr("llmbench.cli.run_suite", _fake_run_suite)
    rc = main([
        "run", "--config", str(config_path), "--hardware", "gpu",
        "--collect-memory-bandwidth",
    ])
    assert rc == 0
    assert captured["hardware_target"] == "gpu"
    assert captured["collect_memory_bandwidth"] is True


def test_main_run_handles_ctrl_c_with_a_clean_message_and_exit_130(tmp_path: Path, monkeypatch, capsys):
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        "models:\n  - name: M\n    path: model.gguf\n    profiles:\n      - name: GPU\n        gpu_layers: -1\n",
        encoding="utf-8",
    )

    def _interrupted(_cfg, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("llmbench.cli.run_suite", _interrupted)
    rc = main(["run", "--config", str(config_path), "--plain"])
    err = capsys.readouterr().err
    assert rc == 130
    assert "abgebrochen" in err and "Traceback" not in err


def test_main_doctor_json_reports_status(tmp_path: Path, monkeypatch, capsys):
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        "models:\n  - name: M\n    path: model.gguf\n    profiles:\n      - name: GPU\n        gpu_layers: -1\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "llmbench.cli.doctor",
        lambda _cfg: {"checks": [], "models": [], "hardware": {"gpus": []}, "warnings": [], "config_fingerprint": "abc"},
    )

    rc = main(["doctor", "--config", str(config_path), "--json"])
    out = capsys.readouterr()
    assert rc == 0
    data = json.loads(out.out)
    assert data["config_fingerprint"] == "abc"


def test_main_compare_dispatches_and_reports_issues(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(
        "llmbench.cli.compare_summaries",
        lambda _inputs, _out: (
            str(tmp_path / "comparison.html"),
            [{"level": "error", "topic": "build", "message": "unterschiedlich"}],
        ),
    )
    rc = main(["compare", "results/A", "results/B", "--strict"])
    out = capsys.readouterr()
    assert rc == 1
    assert "FEHLER" in out.out
    assert "unterschiedlich" in out.out


def test_main_compare_without_strict_returns_zero_even_with_errors(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "llmbench.cli.compare_summaries",
        lambda _inputs, _out: (
            str(tmp_path / "comparison.html"),
            [{"level": "error", "topic": "build", "message": "unterschiedlich"}],
        ),
    )
    rc = main(["compare", "results/A", "results/B"])
    assert rc == 0


# ------------------------------- GPU-API: --backend erzwingt den Build-Typ (CUDA nie still Vulkan)


@pytest.mark.parametrize("choice", ["auto", "cuda", "vulkan", "cpu"])
def test_install_llama_cpp_backend_option_sets_the_requested_build_type(tmp_path: Path, monkeypatch, choice):
    seen = {}

    def _fake(*_a, **_k):
        seen["requested"] = os.environ.get("LLMBENCH_LLAMACPP_BUILD_BACKEND")
        return {"tag": "bTEST", "backend": choice}

    monkeypatch.delenv("LLMBENCH_LLAMACPP_BUILD_BACKEND", raising=False)
    monkeypatch.setattr("llmbench.llama_cpp_setup.ensure_llama_cpp", _fake)
    assert main(["install-llama-cpp", "--root", str(tmp_path), "--backend", choice]) == 0
    assert seen["requested"] == choice
    monkeypatch.delenv("LLMBENCH_LLAMACPP_BUILD_BACKEND", raising=False)


def test_install_llama_cpp_rejects_an_unknown_backend():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["install-llama-cpp", "--backend", "metalx"])
