from __future__ import annotations

from pathlib import Path

from llmbench.download import (
    MODELS,
    RichTqdm,
    _AdaptiveAmountColumn,
    download_models,
    find_downloaded_model,
    get_suite_models,
)


def _task_for(bar: RichTqdm):
    progress = RichTqdm._global_progress
    assert progress is not None
    assert bar.task_id is not None
    return next(task for task in progress.tasks if task.id == bar.task_id)


def test_late_total_update_reaches_rich_task() -> None:
    bar = RichTqdm(total=0, desc="Downloading (incomplete total...)", unit="B")
    try:
        task = _task_for(bar)
        assert task.total is None

        # huggingface_hub.snapshot_download macht genau dieses +=, sobald
        # die Dateigroesse nach dem HEAD/Metadata-Request bekannt wird.
        bar.total += 4_000_000_000
        task = _task_for(bar)
        assert task.total == 4_000_000_000

        bar.update(1_000_000_000)
        task = _task_for(bar)
        assert task.completed == 1_000_000_000
        assert task.percentage == 25.0
    finally:
        RichTqdm.close_all()


def test_unknown_total_never_displays_zero_byte_denominator() -> None:
    bar = RichTqdm(total=0, desc="Downloading (incomplete total...)", unit="B")
    try:
        bar.update(2_393_026_638)
        rendered = str(_AdaptiveAmountColumn().render(_task_for(bar)))
        assert "/0" not in rendered
        assert "geladen" in rendered
    finally:
        RichTqdm.close_all()


def test_iterable_progress_advances_file_counter() -> None:
    bar = RichTqdm(iter(["a", "b", "c"]), total=3, desc="Fetching 3 files")
    try:
        assert list(bar) == ["a", "b", "c"]
        task = _task_for(bar)
        assert bar.n == 3
        assert task.completed == 3
        assert task.total == 3
    finally:
        RichTqdm.close_all()


def test_set_description_str_is_tqdm_compatible() -> None:
    bar = RichTqdm(total=1, desc="Downloading")
    try:
        bar.set_description_str("Download complete")
        assert bar.desc == "Download complete"
        assert _task_for(bar).description == "Download complete"
    finally:
        RichTqdm.close_all()


def test_completed_model_is_recovered_after_progress_callback_error(tmp_path: Path, monkeypatch) -> None:
    def _download_then_fail(**kwargs):
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"GGUF")
        raise AttributeError("'RichTqdm' object has no attribute 'set_description_str'")

    monkeypatch.setattr("llmbench.download.snapshot_download", _download_then_fail)

    download_models(tmp_path, "small", model_names=["Qwen3 8B"])

    found = find_downloaded_model(tmp_path, MODELS["small"]["Qwen3 8B"])
    assert found is not None
    assert found.name == "Qwen3-8B-Q4_K_M.gguf"


def test_shared_catalog_models_and_legacy_llama_only_models_are_separated() -> None:
    # The shared catalog is the same list that Ollama and vLLM offer.
    assert MODELS["small"]["Gemma 3 1B"]["repo_id"] == "ggml-org/gemma-3-1b-it-GGUF"
    assert MODELS["heavy"]["Qwen3.8 27B"]["repo_id"] == "bartowski/Qwen3.8-27B-GGUF"
    assert MODELS["extreme"]["Qwen3 235B"]["estimated_gib"] == 142.0
    assert MODELS["small"]["Granite 4.2 3B"]["repo_id"] == "ibm-granite/granite-4.2-3b-GGUF"

    # Models that only existed for llama.cpp stay selectable but are not part of the standard suite.
    assert MODELS["legacy"]["Qwen3.5-9B"]["repo_id"] == "unsloth/Qwen3.5-9B-GGUF"
    assert MODELS["legacy"]["Gemma-4-12B-IT"]["repo_id"] == "unsloth/gemma-4-12b-it-GGUF"
    assert MODELS["legacy"]["GLM-4.7-Flash"]["repo_id"] == "lmstudio-community/GLM-4.7-Flash-GGUF"
    assert MODELS["legacy"]["Qwen3.5-122B-A10B"]["repo_id"] == "unsloth/Qwen3.5-122B-A10B-GGUF"
    assert MODELS["legacy"]["Mistral-Small-4-119B-2603"]["repo_id"] == ("unsloth/Mistral-Small-4-119B-2603-GGUF")
    assert MODELS["legacy"]["DeepSeek-V4-Flash-0731"]["repo_id"] == "unsloth/DeepSeek-V4-Flash-0731-GGUF"
    assert any("UD-Q4_K_M" in pattern for pattern in MODELS["legacy"]["Mistral-Small-4-119B-2603"]["pattern"])
    assert any("UD-Q4_K_XL" in pattern for pattern in MODELS["legacy"]["DeepSeek-V4-Flash-0731"]["pattern"])

    standard = get_suite_models("all")
    assert "Qwen3.5-9B" not in standard and "Gemma 3 1B" in standard
    assert "Qwen3 235B" not in standard  # extreme is only downloaded when chosen explicitly


# ------------------------------------------------ eine Leiste je Modell (#209)

import io  # noqa: E402

import pytest  # noqa: E402
from rich.console import Console  # noqa: E402

from llmbench import download as dl  # noqa: E402
from llmbench.download import _download_detail  # noqa: E402


def test_hf_helper_bars_are_hidden_and_the_byte_bar_carries_the_model_name() -> None:
    RichTqdm.begin_model("Qwen3 8B")
    try:
        files = RichTqdm(total=1, desc="Fetching 1 files")
        data = RichTqdm(total=1000, desc="Download complete", unit="B")
        rebuild = RichTqdm(total=1000, desc="Reconstruction complete", unit="B")
        second = RichTqdm(total=500, desc="other.gguf", unit="B")
        progress = RichTqdm._global_progress
        assert progress is not None
        by_id = {task.id: task for task in progress.tasks}
        assert by_id[files.task_id].visible is False
        assert by_id[rebuild.task_id].visible is False
        assert by_id[data.task_id].visible is True and by_id[data.task_id].fields["label"] == "Qwen3 8B"
        # nur die erste sichtbare Byte-Leiste bekommt den Modellnamen
        assert by_id[second.task_id].fields["label"] is None
        assert str(dl._LabelColumn().render(by_id[data.task_id])) == "Qwen3 8B"
        assert str(dl._LabelColumn().render(by_id[second.task_id])) == "other.gguf"
    finally:
        RichTqdm.close_all()


def test_end_model_reports_loaded_bytes_once_and_resets_the_session() -> None:
    RichTqdm.begin_model("M")
    data = RichTqdm(total=1000, desc="Download complete", unit="B")
    rebuild = RichTqdm(total=1000, desc="Reconstruction complete", unit="B")
    data.update(1000)
    rebuild.update(1000)
    stats = RichTqdm.end_model()
    assert stats["bytes"] == 1000  # die Rekonstruktion zaehlt nicht doppelt
    assert stats["seconds"] >= 0
    assert RichTqdm._global_progress is None and RichTqdm._model_label is None
    assert RichTqdm.end_model() == {"bytes": 0.0, "seconds": 0.0}


def test_eta_column_only_for_byte_tasks_with_known_total() -> None:
    RichTqdm.begin_model("M")
    try:
        files = RichTqdm(total=3, desc="Fetching 3 files")
        unknown = RichTqdm(total=0, desc="Downloading", unit="B")
        known = RichTqdm(total=1000, desc="Download complete", unit="B")
        progress = RichTqdm._global_progress
        assert progress is not None
        by_id = {task.id: task for task in progress.tasks}
        column = dl._AdaptiveEtaColumn()
        assert str(column.render(by_id[files.task_id])) == ""
        assert str(column.render(by_id[unknown.task_id])) == ""
        assert str(column.render(by_id[known.task_id])) == "Rest --:--"
    finally:
        RichTqdm.close_all()


def test_progress_is_transient_and_not_drawn_without_a_terminal() -> None:
    RichTqdm(total=1, desc="Download complete", unit="B")
    try:
        progress = RichTqdm._global_progress
        assert progress is not None
        assert progress.live.transient is True
        assert progress.disable is True  # pytest hat kein Terminal
    finally:
        RichTqdm.close_all()


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        ({"bytes": 0, "seconds": 5}, ""),
        ({"bytes": 801_600_000, "seconds": 0.4}, " (801.6 MB, 00:00)"),
        ({"bytes": 5_000_000_000, "seconds": 100}, " (5.0 GB, 01:40, 50.0 MB/s)"),
        ({}, ""),
    ],
)
def test_download_detail(stats, expected) -> None:
    assert _download_detail(stats) == expected


def test_download_models_prints_one_summary_line_per_model(tmp_path: Path, monkeypatch) -> None:
    sink = io.StringIO()
    monkeypatch.setattr("llmbench.utils.console", Console(file=sink, force_terminal=False, width=200))

    def _fake_download(**kwargs):
        # huggingface_hub meldet dieselben Bytes zweimal plus einen Dateizaehler
        files = kwargs["tqdm_class"](total=1, desc="Fetching 1 files")
        data = kwargs["tqdm_class"](total=2_000_000, desc="Download complete", unit="B")
        rebuild = kwargs["tqdm_class"](total=2_000_000, desc="Reconstruction complete", unit="B")
        data.update(2_000_000)
        rebuild.update(2_000_000)
        files.update(1)
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"GGUF")

    monkeypatch.setattr("llmbench.download.snapshot_download", _fake_download)
    download_models(tmp_path, "small", model_names=["Qwen3 8B"])

    text = sink.getvalue()
    assert "[1/1] Lade Qwen3 8B (Qwen/Qwen3-8B-GGUF)" in text
    assert "[OK] Qwen3 8B ist bereit (2.0 MB" in text
    assert text.count("ist bereit") == 1
    assert "Download complete" not in text and "Reconstruction" not in text
    assert RichTqdm._global_progress is None


def test_download_models_skips_the_detail_for_cache_hits_and_counts_only_missing(tmp_path: Path, monkeypatch) -> None:
    sink = io.StringIO()
    monkeypatch.setattr("llmbench.utils.console", Console(file=sink, force_terminal=False, width=200))
    present = tmp_path / "Qwen3_8B"
    present.mkdir()
    (present / "Qwen3-8B-Q4_K_M.gguf").write_bytes(b"GGUF")

    def _cached(**kwargs):
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "gemma-3-1b-it-Q4_K_M.gguf").write_bytes(b"GGUF")

    monkeypatch.setattr("llmbench.download.snapshot_download", _cached)
    download_models(tmp_path, "small", model_names=["Qwen3 8B", "Gemma 3 1B"])
    text = sink.getvalue()
    assert "[OK] Qwen3 8B bereits vorhanden" in text
    assert "[1/1] Lade Gemma 3 1B" in text
    assert "[OK] Gemma 3 1B ist bereit: " in text  # kein Detail ohne geladene Bytes


def test_xet_creation_time_descriptions_are_not_counted_twice() -> None:
    """huggingface_hub >= 2.7 legt die Leisten als "Downloading bytes" und
    "Reconstructing (incomplete total...)" an und benennt sie erst am Ende um."""
    RichTqdm.begin_model("Qwen4 35B-A3B")
    transfer = RichTqdm(total=0, desc="Downloading bytes", unit="B")
    rebuild = RichTqdm(total=0, desc="Reconstructing (incomplete total...)", unit="B")
    progress = RichTqdm._global_progress
    assert progress is not None
    assert next(t for t in progress.tasks if t.id == rebuild.task_id).visible is False
    transfer.total = 32_900_000_000
    rebuild.total = 32_900_000_000
    transfer.update(32_900_000_000)
    rebuild.update(32_900_000_000)
    assert RichTqdm.end_model()["bytes"] == 32_900_000_000
