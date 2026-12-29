"""Integration tests for SGLang Beta (#205): catalog, setup, CLI, reporting, provenance."""

from __future__ import annotations

from pathlib import Path

from llmbench import backend_model_select, model_catalog
from llmbench.cli import build_parser
from llmbench.context_capability import build_context_capability
from llmbench.doctor import check_model_reference
from llmbench.pdf_report import generate_run_pdf
from llmbench.provenance import condition_rows
from llmbench.report import generate_run_html
from llmbench.runner import _tool_info


def test_sglang_shares_model_catalog_with_vllm():
    assert "sglang" in model_catalog.BACKENDS
    for model in model_catalog.CATALOG:
        assert model.reference("sglang") == model.reference("vllm")


def test_sglang_model_select_writes_profile_and_prepares_hf_models(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "benchmark.yaml"
    cfg.write_text("tools:\n  backend: sglang\n  sglang_image: custom-sglang\n", encoding="utf-8")
    monkeypatch.setattr(backend_model_select.console, "input", lambda *_a: "1")
    called: list[tuple] = []
    monkeypatch.setattr(
        "llmbench.vllm_setup.pull_selected_models",
        lambda *a, **kw: called.append((a, kw)),
    )

    selected = backend_model_select.select_models_for_backend(
        cfg, tmp_path / "models", prepare_selected=True
    )
    assert selected == ["unsloth/gemma-3-1b-it"]
    assert called[0][0] == (tmp_path.resolve(), selected)
    assert called[0][1]["image"] == "custom-sglang"
    assert called[0][1]["backend_name"] == "sglang"

    data = (tmp_path / "benchmark.yaml").read_text(encoding="utf-8")
    assert "SGLang-1GPU" in data


def test_sglang_doctor_rejects_ollama_tag_and_context_capability_requires_verification():
    problem = check_model_reference("sglang", "qwen3:8b", exists=False)
    assert problem is not None and problem["level"] == "error"

    unverified = build_context_capability({
        "rows": [{"n_prompt": 512, "n_gen": 128, "n_depth": 4096, "avg_ts": 50.0, "backend": "sglang"}]
    })
    assert unverified["maximum_verified_context"] is None


def test_sglang_cli_accepts_install_and_uninstall():
    parser = build_parser()
    ins = parser.parse_args(["install-backend", "--backend", "sglang"])
    unins = parser.parse_args(["uninstall-backend", "--backend", "sglang", "--yes"])
    assert ins.backend == "sglang"
    assert unins.backend == "sglang"


def test_sglang_tool_info_provenance_and_reports(tmp_path: Path, monkeypatch):
    digest = "lmsysorg/sglang:v1.0.0@sha256:" + "d" * 64
    monkeypatch.setattr("llmbench.docker_backend.image_digest", lambda _img: digest)
    cfg = {
        "project": {"hash_tools": True},
        "tools": {"backend": "sglang", "sglang_image": digest},
    }
    tools = _tool_info(cfg)
    assert tools["sglang"] == {"image": digest, "digest": digest}

    summary = {
        "schema_version": 2,
        "llmbench_version": "1.7.1",
        "server_name": "SRV-SGL",
        "backend": "sglang",
        "config_fingerprint": "fp-sgl",
        "config": {"benchmark": {"repetitions": 2}},
        "tools": tools,
        "hardware": {"cpu": {"name": "CPU"}, "memory": {"total_bytes": 8 * 1024**3}, "gpus": []},
        "models": [{
            "model": {"name": "Qwen3 8B", "path": "Qwen/Qwen3-8B", "sha256": None},
            "profiles": [{
                "name": "SGLang-1GPU",
                "settings": {"gpu_layers": -1},
                "benchmarks": {
                    "generation": {
                        "kind": "generation",
                        "status": "ok",
                        "rows": [{"test": "tg128", "n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 88.5, "stddev_ts": 0.5, "backend": "sglang"}],
                    }
                },
            }],
        }],
    }
    rows = dict(condition_rows(summary))
    assert rows["Backend"] == "sglang"
    assert rows["Container-Image"] == digest

    html_out = tmp_path / "report.html"
    generate_run_html(summary, html_out)
    assert "sglang" in html_out.read_text(encoding="utf-8")

    pdf_out = tmp_path / "report.pdf"
    generate_run_pdf(summary, pdf_out)
    assert pdf_out.exists() and pdf_out.stat().st_size > 2000
