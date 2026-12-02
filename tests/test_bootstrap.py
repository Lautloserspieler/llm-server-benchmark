from pathlib import Path

import pytest
import yaml

from llmbench import bootstrap
from llmbench.bootstrap import (
    bootstrap_config,
    discover_llama_binaries,
    discover_models,
    unique_model_name,
)


def _make_project(root: Path) -> None:
    (root / "models").mkdir()
    (root / "tools" / "llama.cpp").mkdir(parents=True)
    (root / "models" / "A.gguf").write_bytes(b"a")
    (root / "models" / "B.gguf").write_bytes(b"b")
    (root / "tools" / "llama.cpp" / "llama-bench.exe").write_bytes(b"")
    (root / "tools" / "llama.cpp" / "llama-server.exe").write_bytes(b"")
    (root / "benchmark.example.yaml").write_text("models: []\n", encoding="utf-8")


def test_available_cpu_threads_respects_affinity(monkeypatch):
    monkeypatch.setattr(bootstrap.os, "sched_getaffinity", lambda _pid: {2, 3}, raising=False)
    monkeypatch.setattr(bootstrap.os, "cpu_count", lambda: 32)
    assert bootstrap._available_cpu_threads() == 2


@pytest.mark.parametrize("unavailable", ["missing", "denied"])
@pytest.mark.parametrize("cpu_count,expected", [(16, 16), (None, 1)])
def test_available_cpu_threads_falls_back_without_usable_affinity(monkeypatch, unavailable, cpu_count, expected):
    def denied(_pid):
        raise OSError("affinity unavailable")

    if unavailable == "missing":
        monkeypatch.delattr(bootstrap.os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(bootstrap.os, "sched_getaffinity", denied, raising=False)
    monkeypatch.setattr(bootstrap.os, "cpu_count", lambda: cpu_count)
    assert bootstrap._available_cpu_threads() == expected


def test_bootstrap_discovers_gguf_and_preserves_existing(tmp_path: Path):
    root = tmp_path
    _make_project(root)

    result = bootstrap_config(
        root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models"
    )
    assert result["models_added"] == 2
    assert result["llama_binaries_found"] is True
    cfg = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    assert {m["name"] for m in cfg["models"]} == {"A", "B"}
    assert all(m["profiles"][0]["gpu_layers"] == -1 for m in cfg["models"])
    assert {
        (record["model"], record["profile"], record["gpu_layers"])
        for record in cfg["_llmbench_bootstrap_gpu_layers"]
    } == {
        (model["name"], profile["name"], profile["gpu_layers"])
        for model in cfg["models"] for profile in model["profiles"]
    }

    result2 = bootstrap_config(
        root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models"
    )
    assert result2["models_added"] == 0
    cfg2 = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    assert len(cfg2["models"]) == 2


def test_cpu_only_auto_uses_all_available_threads(tmp_path: Path, monkeypatch):
    root = tmp_path
    _make_project(root)
    monkeypatch.setattr("llmbench.bootstrap._available_cpu_threads", lambda: 20)
    (root / "benchmark.yaml").write_text(
        yaml.safe_dump({
            "models": [
                {
                    "name": "A",
                    "path": "models/A.gguf",
                    "profiles": [
                        {"name": "Full-GPU", "gpu_layers": -1, "threads": "auto"},
                        {"name": "CPU-Only", "gpu_layers": 0, "threads": "auto"},
                    ],
                }
            ]
        }),
        encoding="utf-8",
    )

    result = bootstrap_config(
        root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models"
    )
    cfg = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    by_name = {model["name"]: model for model in cfg["models"]}

    a_profiles = {profile["name"]: profile for profile in by_name["A"]["profiles"]}
    assert a_profiles["Full-GPU"]["threads"] == "auto"
    assert a_profiles["CPU-Only"]["threads"] == 20
    assert any("alle 20 verfuegbaren CPU-Threads" in warning for warning in result["warnings"])

    # Neu erkannte Modelle bekommen dieselbe Vollauslastungs-Vorgabe direkt.
    b_profiles = {profile["name"]: profile for profile in by_name["B"]["profiles"]}
    assert b_profiles["CPU-Only"]["threads"] == 20


def test_explicit_cpu_thread_count_is_preserved(tmp_path: Path, monkeypatch):
    root = tmp_path
    _make_project(root)
    monkeypatch.setattr("llmbench.bootstrap._available_cpu_threads", lambda: 20)
    (root / "benchmark.yaml").write_text(
        yaml.safe_dump({
            "models": [
                {
                    "name": "A",
                    "path": "models/A.gguf",
                    "profiles": [{"name": "CPU-Only", "gpu_layers": 0, "threads": 8}],
                }
            ]
        }),
        encoding="utf-8",
    )

    bootstrap_config(
        root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models"
    )
    cfg = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    model_a = next(model for model in cfg["models"] if model["name"] == "A")
    assert model_a["profiles"][0]["threads"] == 8


def test_same_filename_in_different_folders_gets_distinct_names(tmp_path: Path):
    """Sonst landen beide Modelle im selben Ergebnisordner und das zweite
    ueberschreibt die Rohdaten des ersten."""
    root = tmp_path
    _make_project(root)
    (root / "models" / "q4").mkdir()
    (root / "models" / "q8").mkdir()
    (root / "models" / "q4" / "mixtral.gguf").write_bytes(b"4")
    (root / "models" / "q8" / "mixtral.gguf").write_bytes(b"8")

    bootstrap_config(root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models")
    cfg = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    names = [m["name"] for m in cfg["models"]]
    assert len(names) == len(set(names)), names
    assert "mixtral" in names
    assert any(n.startswith("mixtral-") for n in names)


def test_unique_model_name_falls_back_to_hash(tmp_path: Path):
    path = tmp_path / "x" / "model.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    assert unique_model_name(path, set()) == "model"
    assert unique_model_name(path, {"model"}) == "model-x"
    third = unique_model_name(path, {"model", "model-x"})
    assert third.startswith("model-") and third not in {"model-x"}


def test_llama_discovery_stays_inside_the_project(tmp_path: Path, monkeypatch):
    """Eine systemweite Suche koennte die bewusst eingefrorene llama.cpp
    still durch eine andere ersetzen."""
    root = tmp_path / "project"
    (root / "tools" / "llama.cpp").mkdir(parents=True)

    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "llama-bench").write_bytes(b"")
    (outside / "llama-server").write_bytes(b"")
    monkeypatch.chdir(outside)
    monkeypatch.setattr("shutil.which", lambda name: str(outside / name))

    assert discover_llama_binaries(root) is None
    assert discover_llama_binaries(root, allow_system_search=True) == str(outside.resolve())


def test_model_discovery_ignores_system_paths_by_default(tmp_path: Path):
    root = tmp_path
    (root / "models").mkdir()
    (root / "models" / "only.gguf").write_bytes(b"x")
    found = discover_models(root, root / "models")
    assert [p.name for p in found] == ["only.gguf"]


def test_bootstrap_warns_about_missing_configured_model(tmp_path: Path):
    root = tmp_path
    _make_project(root)
    (root / "benchmark.yaml").write_text(
        yaml.safe_dump({"models": [{"name": "weg", "path": "models/weg.gguf",
                                    "profiles": [{"name": "GPU", "gpu_layers": -1}]}]}),
        encoding="utf-8",
    )
    result = bootstrap_config(
        root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models"
    )
    assert any("weg" in w for w in result["warnings"])


def test_bootstrap_keeps_runtime_model_references(tmp_path: Path):
    root = tmp_path
    _make_project(root)
    (root / "benchmark.yaml").write_text(
        yaml.safe_dump({"models": [{"name": "gemma3:1b", "path": "gemma3:1b",
                                    "profiles": [{"name": "GPU", "gpu_layers": -1}]}]}),
        encoding="utf-8",
    )
    result = bootstrap_config(
        root / "benchmark.yaml", root, root / "tools" / "llama.cpp", root / "models"
    )
    saved = yaml.safe_load((root / "benchmark.yaml").read_text(encoding="utf-8"))
    assert saved["models"][0]["path"] == "gemma3:1b"
    assert not any("gemma3" in w and "fehlt" in w for w in result["warnings"])


def test_bootstrap_does_not_add_unselected_gguf_to_vllm(tmp_path: Path):
    _make_project(tmp_path)
    (tmp_path / "models" / "unselected.gguf").write_bytes(b"GGUF")
    config = tmp_path / "benchmark.yaml"
    config.write_text(yaml.safe_dump({"tools": {"backend": "vllm"}, "models": [
        {"name": "Selected", "path": "org/model", "profiles": [{"name": "GPU", "gpu_layers": -1}]},
    ]}), encoding="utf-8")
    result = bootstrap_config(config, tmp_path, tmp_path / "tools/llama.cpp", tmp_path / "models")
    saved = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert [model["path"] for model in saved["models"]] == ["org/model"]
    assert result["models_added"] == 0
