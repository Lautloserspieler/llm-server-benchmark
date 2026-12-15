"""Automatischer Download der standardisierten GGUF-Benchmark-Modelle."""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TypedDict

from rich.filesize import decimal
from rich.progress import BarColumn, Progress, ProgressColumn, Task, TaskID
from rich.text import Text

from . import model_catalog
from .bootstrap import logical_model_path, shard_info, shard_set_complete
from .i18n import _
from .progress import format_duration
from .utils import safe_name

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

snapshot_download: Any
try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None


class ModelConfig(TypedDict):
    repo_id: str
    pattern: list[str]
    filename_hint: str
    estimated_gib: float


# Modelle, die es nur fuer llama.cpp gab. Sie bleiben waehlbar, gehoeren aber nicht
# zur Standardsuite: auf den anderen Backends gibt es sie nicht, Ergebnisse waeren
# dort nicht vergleichbar.
_LEGACY_LLAMA_ONLY: dict[str, ModelConfig] = {
    "Qwen3.5-9B": {
        "repo_id": "unsloth/Qwen3.5-9B-GGUF",
        "pattern": ["*Q4_K_M*.gguf", "*q4_k_m*.gguf"],
        "filename_hint": "qwen3.5-9b",
        "estimated_gib": 6.0,
    },
    "Gemma-4-12B-IT": {
        "repo_id": "unsloth/gemma-4-12b-it-GGUF",
        "pattern": ["*Q4_K_M*.gguf", "*q4_k_m*.gguf"],
        "filename_hint": "gemma-4-12b-it",
        "estimated_gib": 7.0,
    },
    "GLM-4.7-Flash": {
        "repo_id": "lmstudio-community/GLM-4.7-Flash-GGUF",
        "pattern": ["*Q4_K_M*.gguf", "*q4_k_m*.gguf"],
        "filename_hint": "glm-4.7-flash",
        "estimated_gib": 19.0,
    },
    "Qwen3.5-122B-A10B": {
        "repo_id": "unsloth/Qwen3.5-122B-A10B-GGUF",
        "pattern": ["*Q4_K_M*.gguf", "*q4_k_m*.gguf"],
        "filename_hint": "qwen3.5-122b-a10b",
        "estimated_gib": 72.0,
    },
    "Mistral-Small-4-119B-2603": {
        "repo_id": "unsloth/Mistral-Small-4-119B-2603-GGUF",
        "pattern": ["*UD-Q4_K_M*.gguf", "*ud-q4_k_m*.gguf"],
        "filename_hint": "mistral-small-4-119b-2603",
        "estimated_gib": 69.0,
    },
    "DeepSeek-V4-Flash-0731": {
        "repo_id": "unsloth/DeepSeek-V4-Flash-0731-GGUF",
        "pattern": ["*UD-Q4_K_XL*.gguf", "*ud-q4_k_xl*.gguf"],
        "filename_hint": "deepseek-v4-flash-0731",
        "estimated_gib": 145.0,
    },
}


def _catalog_suites() -> dict[str, dict[str, ModelConfig]]:
    """llama.cpp suites from the shared catalog: the same models as on every other backend."""
    suites: dict[str, dict[str, ModelConfig]] = {"small": {}, "mid": {}, "heavy": {}, "extreme": {}}
    for model in model_catalog.models_for_backend("llama_cpp"):
        reference = model.reference("llama_cpp")
        assert reference is not None
        suites[model.tier.lower() if model.tier.lower() in suites else "heavy"][model.name] = {
            "repo_id": reference.ref,
            "pattern": list(reference.patterns),
            "filename_hint": reference.filename_hint,
            "estimated_gib": model.estimated_gib,
        }
    return suites


MODELS: dict[str, dict[str, ModelConfig]] = {**_catalog_suites(), "legacy": _LEGACY_LLAMA_ONLY}

# "all" bleibt absichtlich die normale Standard-Suite. Das Extreme-Modell wird
# nur explizit geladen, damit Setup/CI nicht versehentlich >100 GiB nachladen.
STANDARD_SUITE_NAMES = ("small", "mid", "heavy")


SELECTION_FILENAME = ".llmbench-model-selection.json"

# Gespeicherte Auswahlen aus der kurzen 2026-Qwen-Suite automatisch migrieren.
# Die Datei des alten Modells bleibt unangetastet; nur die Standardauswahl
# verweist ab jetzt auf den architektonisch unabhaengigen GLM-Slot.
MODEL_SELECTION_ALIASES = {
    "Qwen3.5-35B-A3B": "GLM-4.7-Flash",
    # Spelling of the shared catalog (same model, same GGUF repository).
    "Qwen3.8-27B": "Qwen3.8 27B",
}


class _AdaptivePercentColumn(ProgressColumn):
    """Zeigt Prozent nur an, wenn die Gesamtgroesse bereits bekannt ist."""

    def render(self, task: Task) -> Text:
        if task.total is None or task.total <= 0:
            return Text("   -- ")
        return Text(f"{task.percentage:5.1f}%")


class _AdaptiveAmountColumn(ProgressColumn):
    """Zeigt Bytes bei Downloads und Zaehler bei Datei-Tasks an."""

    def render(self, task: Task) -> Text:
        unit = str(task.fields.get("unit") or "it")
        if unit == "B":
            completed = decimal(int(max(0, task.completed)))
            if task.total is None or task.total <= 0:
                return Text(f"{completed} geladen")
            return Text(f"{completed}/{decimal(int(task.total))}")

        completed_count = int(max(0, task.completed))
        if task.total is None or task.total <= 0:
            return Text(str(completed_count))
        return Text(f"{completed_count}/{int(task.total)}")


class _LabelColumn(ProgressColumn):
    """Zeigt den Modellnamen der aktuellen Sitzung, sonst die Beschreibung des Tasks."""

    def render(self, task: Task) -> Text:
        label = str(task.fields.get("label") or task.description)
        return Text(label, style="bold blue", justify="right")


class _AdaptiveEtaColumn(ProgressColumn):
    """Restzeit nur fuer Byte-Tasks mit bekannter Gesamtgroesse."""

    def render(self, task: Task) -> Text:
        if str(task.fields.get("unit") or "it") != "B" or not task.total or task.total <= 0:
            return Text("")
        remaining = task.time_remaining
        if remaining is None:
            return Text(_("Rest --:--"))
        return Text(_("Rest {dauer}").format(dauer=format_duration(remaining)))


class _AdaptiveSpeedColumn(ProgressColumn):
    """Zeigt Downloadgeschwindigkeit nur fuer Byte-Tasks an."""

    def render(self, task: Task) -> Text:
        if str(task.fields.get("unit") or "it") != "B":
            return Text("")
        if task.speed is None or task.speed <= 0:
            return Text("--/s")
        return Text(f"{decimal(int(task.speed))}/s")


class RichTqdm:
    """tqdm-kompatible Rich-Bridge fuer ``huggingface_hub``."""

    _global_progress: Progress | None = None
    _lock = threading.RLock()
    # Pro Modell genau eine sichtbare Byte-Leiste: huggingface_hub meldet dieselben Bytes
    # als "Download complete" und "Reconstruction complete" und zusaetzlich einen Dateizaehler.
    # huggingface_hub (Xet) legt "Reconstructing (incomplete total...)" an und benennt die
    # Leiste spaeter in "Reconstruction complete" um; beide Namen muessen verborgen werden,
    # sonst zaehlen dieselben Bytes doppelt.
    _HIDDEN_PREFIXES = ("Reconstruct", "Fetching")
    _model_label: str | None = None
    _model_started: float | None = None
    _labelled = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from llmbench.utils import console

        self.iterable: Iterable[Any] | None = args[0] if args else kwargs.get("iterable")
        self.desc = str(kwargs.get("desc") or "Download")
        self.unit = str(kwargs.get("unit") or "it")
        self.n = float(kwargs.get("initial") or 0)
        self._total = float(kwargs.get("total") or 0)
        self.disable = bool(kwargs.get("disable", False))
        self.task_id: TaskID | None = None

        if self.disable:
            return

        with self._lock:
            if RichTqdm._global_progress is None:
                RichTqdm._global_progress = Progress(
                    _LabelColumn(),
                    BarColumn(bar_width=None),
                    _AdaptivePercentColumn(),
                    "•",
                    _AdaptiveAmountColumn(),
                    "•",
                    _AdaptiveSpeedColumn(),
                    _AdaptiveEtaColumn(),
                    console=console,
                    # Die Leiste verschwindet nach dem Modell; ohne Terminal (Umleitung,
                    # CI) wird gar nichts gezeichnet, es bleibt bei den Textzeilen.
                    transient=True,
                    disable=not console.is_terminal,
                )
                RichTqdm._global_progress.start()

            visible = not self.desc.startswith(self._HIDDEN_PREFIXES)
            label = None
            if visible and self.unit == "B" and RichTqdm._model_label and not RichTqdm._labelled:
                label = RichTqdm._model_label
                RichTqdm._labelled = True
            self.task_id = RichTqdm._global_progress.add_task(
                self.desc,
                total=self._display_total(self._total),
                completed=int(self.n),
                visible=visible,
                unit=self.unit,
                label=label,
            )

    @staticmethod
    def _display_total(value: float | int | None) -> float | None:
        if value is None or value <= 0:
            return None
        return float(value)

    @property
    def total(self) -> float:
        return self._total

    @total.setter
    def total(self, value: float | int | None) -> None:
        self._total = float(value or 0)
        progress = RichTqdm._global_progress
        if progress is None or self.task_id is None:
            return
        with self._lock:
            progress.update(self.task_id, total=self._display_total(value))

    def update(self, n: float | int | None = 1) -> None:
        advance = float(1 if n is None else n)
        self.n += advance
        progress = RichTqdm._global_progress
        if progress is None or self.task_id is None:
            return
        with self._lock:
            progress.update(self.task_id, advance=advance)

    def reset(self, total: float | int | None = None) -> None:
        self.n = 0.0
        if total is not None:
            self._total = float(total)
        progress = RichTqdm._global_progress
        if progress is None or self.task_id is None:
            return
        with self._lock:
            progress.update(self.task_id, completed=0, total=self._display_total(self._total))

    def refresh(self, *_args: Any, **_kwargs: Any) -> None:
        progress = RichTqdm._global_progress
        if progress is not None:
            with self._lock:
                progress.refresh()

    def close(self) -> None:
        self.refresh()

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        self.desc = str(desc or "")
        progress = RichTqdm._global_progress
        if progress is not None and self.task_id is not None:
            with self._lock:
                progress.update(self.task_id, description=self.desc)
        if refresh:
            self.refresh()

    def set_description_str(self, desc: str | None = None, refresh: bool = True) -> None:
        """tqdm-Kompatibilitaet fuer aktuelle huggingface_hub/Xet-Downloads."""
        self.set_description(desc, refresh=refresh)

    def set_postfix(self, **_kwargs: Any) -> None:
        return None

    def set_postfix_str(self, _text: str, refresh: bool = False) -> None:
        if refresh:
            self.refresh()

    @property
    def format_dict(self) -> dict[str, float]:
        rate = 0.0
        progress = RichTqdm._global_progress
        if progress is not None and self.task_id is not None:
            task = next((item for item in progress.tasks if item.id == self.task_id), None)
            if task is not None and task.speed is not None:
                rate = float(task.speed)
        return {"rate": rate, "n": self.n, "total": self._total}

    def __iter__(self) -> Iterator[Any]:
        if self.iterable is None:
            return
        try:
            for item in self.iterable:
                yield item
                self.update(1)
        finally:
            self.close()

    def __enter__(self) -> RichTqdm:
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.close()

    @classmethod
    def get_lock(cls) -> threading.RLock:
        return cls._lock

    @classmethod
    def set_lock(cls, lock: threading.RLock) -> None:
        cls._lock = lock

    @classmethod
    def begin_model(cls, label: str) -> None:
        """Neue Sitzung fuer ein Modell: eigene Leiste, Modellname als Beschriftung."""
        cls.close_all()
        with cls._lock:
            cls._model_label = label
            cls._model_started = time.perf_counter()
            cls._labelled = False

    @classmethod
    def end_model(cls) -> dict[str, float]:
        """Beendet die Sitzung und liefert die geladenen Bytes und die Dauer in Sekunden."""
        with cls._lock:
            progress = cls._global_progress
            loaded = 0.0
            if progress is not None:
                loaded = sum(
                    float(task.completed)
                    for task in progress.tasks
                    if task.visible and str(task.fields.get("unit") or "it") == "B"
                )
            started = cls._model_started
            seconds = (time.perf_counter() - started) if started is not None else 0.0
            cls._model_label = None
            cls._model_started = None
            cls._labelled = False
        cls.close_all()
        return {"bytes": loaded, "seconds": seconds}

    @classmethod
    def close_all(cls) -> None:
        with cls._lock:
            if cls._global_progress is not None:
                cls._global_progress.stop()
                cls._global_progress = None


def get_suite_models(suite: str) -> dict[str, ModelConfig]:
    target_models: dict[str, ModelConfig] = {}
    if suite == "all":
        for name in STANDARD_SUITE_NAMES:
            target_models.update(MODELS[name])
    elif suite in MODELS:
        target_models.update(MODELS[suite])
    else:
        allowed = ", ".join((*STANDARD_SUITE_NAMES, "extreme", "all"))
        raise ValueError(f"Unbekannte Suite: {suite}. Erlaubt: {allowed}.")
    return target_models


def get_catalog_models() -> dict[str, ModelConfig]:
    """Gesamter Katalog inklusive optionaler Extreme-Modelle."""
    catalog: dict[str, ModelConfig] = {}
    for category in MODELS.values():
        catalog.update(category)
    return catalog


def get_models_by_name(model_names: Iterable[str]) -> dict[str, ModelConfig]:
    """Loest eine explizite Modellauswahl gegen den gesamten Modellkatalog auf."""
    catalog = get_catalog_models()
    requested = list(dict.fromkeys(str(name).strip() for name in model_names if str(name).strip()))
    unknown = [name for name in requested if name not in catalog]
    if unknown:
        raise ValueError(
            "Unbekannte Standard-Modelle: " + ", ".join(unknown) + ". Erlaubt: " + ", ".join(catalog)
        )
    return {name: catalog[name] for name in requested}


def selection_path(models_dir: str | Path) -> Path:
    return Path(models_dir) / SELECTION_FILENAME


def load_model_selection(models_dir: str | Path) -> list[str] | None:
    """Laedt die beim Setup gespeicherte Modellauswahl, falls vorhanden."""
    path = selection_path(models_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        names = data.get("models") if isinstance(data, dict) else None
        if not isinstance(names, list):
            return None
        migrated = [
            MODEL_SELECTION_ALIASES.get(str(name), str(name))
            for name in names
        ]
        return list(get_models_by_name(migrated))
    except (OSError, ValueError, json.JSONDecodeError, TypeError):
        return None


def save_model_selection(models_dir: str | Path, model_names: Iterable[str]) -> Path:
    """Speichert die Setup-Auswahl im Models-Ordner, der auch in Docker gemountet wird."""
    root = Path(models_dir)
    root.mkdir(parents=True, exist_ok=True)
    names = list(get_models_by_name(model_names))
    path = selection_path(root)
    path.write_text(
        json.dumps({"version": 1, "models": names}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def _target_models(
    models_dir: str | Path,
    suite: str,
    model_names: Iterable[str] | None = None,
) -> dict[str, ModelConfig]:
    if model_names is not None:
        return get_models_by_name(model_names)
    use_saved = os.environ.get("LLMBENCH_USE_SAVED_SELECTION", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
        "ja",
    }
    if suite == "all" and use_saved:
        saved = load_model_selection(models_dir)
        if saved is not None:
            return get_models_by_name(saved)
    return get_suite_models(suite)


def _matches_patterns(filename: str, patterns: list[str]) -> bool:
    lowered = filename.lower()
    return any(fnmatch.fnmatch(lowered, pattern.lower()) for pattern in patterns)


def find_downloaded_model(models_dir: str | Path, config: ModelConfig) -> Path | None:
    """Findet ein vollstaendiges lokales Exemplar eines Manifest-Modells."""
    root = Path(models_dir)
    if not root.exists():
        return None
    hint = config["filename_hint"].lower()
    candidates: set[Path] = set()
    for file_path in root.rglob("*.gguf"):
        name = file_path.name.lower()
        if hint not in name or not _matches_patterns(file_path.name, config["pattern"]):
            continue
        first = logical_model_path(file_path).resolve()
        if shard_info(first) and not shard_set_complete(first):
            continue
        if first.exists():
            candidates.add(first)
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: str(item).lower())[0]


def verify_suite(
    models_dir: str | Path,
    suite: str = "all",
    model_names: Iterable[str] | None = None,
) -> tuple[bool, list[str]]:
    target_models = _target_models(models_dir, suite, model_names)
    missing = [
        name for name, config in target_models.items()
        if find_downloaded_model(models_dir, config) is None
    ]
    return not missing, missing


def _warn_free_space(out_dir: Path, missing: list[tuple[str, ModelConfig]]) -> None:
    from llmbench.utils import print_msg

    if not missing:
        return
    estimated = sum(config["estimated_gib"] for _name, config in missing)
    try:
        free_gib = shutil.disk_usage(out_dir).free / (1024 ** 3)
    except OSError:
        return
    if free_gib < estimated:
        print_msg(
            f"WARNUNG: ca. {estimated:.0f} GiB koennen fuer die fehlenden Modelle benoetigt werden, "
            f"aber auf dem Ziellaufwerk sind nur {free_gib:.1f} GiB frei.",
            style="bold yellow",
        )


def _download_detail(stats: dict[str, float]) -> str:
    """Kurzinfo ``(1.0 GB, 00:23, 44.1 MB/s)`` zu einem fertigen Download, leer bei Cache-Treffern."""
    loaded = int(stats.get("bytes") or 0)
    seconds = float(stats.get("seconds") or 0.0)
    if loaded <= 0:
        return ""
    parts = [decimal(loaded), format_duration(seconds)]
    if seconds >= 1.0:
        parts.append(f"{decimal(int(loaded / seconds))}/s")
    return " (" + ", ".join(parts) + ")"


def download_models(
    models_dir: str | Path,
    suite: str = "small",
    model_names: Iterable[str] | None = None,
) -> None:
    """Laedt fehlende Standard-Modelle und prueft nur die angeforderte Auswahl."""
    if snapshot_download is None:
        raise RuntimeError(
            "Das Paket 'huggingface_hub' ist nicht installiert. "
            "Bitte fuehre 'pip install huggingface_hub' oder das Setup erneut aus."
        )

    import warnings

    warnings.filterwarnings("ignore", message="The `local_dir_use_symlinks` argument is deprecated")
    from llmbench.utils import print_err, print_msg, print_panel

    out_dir = Path(models_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    target_models = _target_models(out_dir, suite, model_names)

    missing_before = [
        (name, config) for name, config in target_models.items()
        if find_downloaded_model(out_dir, config) is None
    ]
    _warn_free_space(out_dir, missing_before)

    label = "Auswahl" if model_names is not None or os.environ.get("LLMBENCH_USE_SAVED_SELECTION") else f"Suite '{suite}'"
    print_panel(
        f"Zielverzeichnis: {out_dir}\n"
        f"Modelle angefordert: {len(target_models)}\n"
        f"Bereits vollstaendig: {len(target_models) - len(missing_before)}\n"
        "HF-Cache: Aktiv (bereits geladene Dateien werden wiederverwendet)",
        title=f"Starte Modell-Download: {label}",
    )

    failures: list[str] = []
    to_load = len(missing_before)
    position = 0
    try:
        for name, config in target_models.items():
            existing = find_downloaded_model(out_dir, config)
            if existing is not None:
                print_msg(_("[OK] {name} bereits vorhanden: {path}").format(name=name, path=existing), style="green")
                continue

            position += 1
            print_msg(
                "\n[cyan]"
                + _("[{index}/{total}] Lade {name} ({repo}) ...").format(
                    index=position, total=to_load, name=name, repo=config["repo_id"]
                )
                + "[/cyan]"
            )
            target_dir = out_dir / safe_name(name)
            target_dir.mkdir(parents=True, exist_ok=True)
            RichTqdm.begin_model(name)
            try:
                snapshot_download(
                    repo_id=config["repo_id"],
                    allow_patterns=config["pattern"],
                    local_dir=str(target_dir),
                    local_dir_use_symlinks=False,
                    token=token,
                    tqdm_class=RichTqdm,
                )
                stats = RichTqdm.end_model()
                found = find_downloaded_model(out_dir, config)
                if found is None:
                    raise RuntimeError(
                        "Download endete ohne ein vollstaendiges passendes GGUF-Modell; "
                        "bei Shard-Modellen muessen alle Teile vorhanden sein."
                    )
                print_msg(
                    _("[OK] {name} ist bereit{detail}: {path}").format(
                        name=name, detail=_download_detail(stats), path=found
                    ),
                    style="bold green",
                )
            except Exception as exc:
                stats = RichTqdm.end_model()
                # huggingface_hub/Xet kann erst nach einem vollstaendig
                # rekonstruierten Download beim Aktualisieren der Progress-Bar
                # scheitern. In diesem Fall darf ein bereits gueltiges lokales
                # GGUF nicht als fehlgeschlagen gewertet werden.
                recovered = find_downloaded_model(out_dir, config)
                if recovered is not None:
                    print_msg(
                        _("[OK] {name} wurde vollstaendig geladen und lokal erkannt{detail}: {path}").format(
                            name=name, detail=_download_detail(stats), path=recovered
                        ),
                        style="bold green",
                    )
                    print_msg(
                        _("Hinweis: Der Downloader meldete danach nur noch einen Fortschritts-/Abschlussfehler: {exc}").format(
                            exc=exc
                        ),
                        style="yellow",
                    )
                    continue

                message = f"{name}: {exc}"
                failures.append(message)
                print_err(_("Fehler beim Herunterladen von {message}").format(message=message))
    finally:
        RichTqdm.close_all()

    complete, missing = verify_suite(out_dir, suite, model_names=model_names)
    if failures or not complete:
        details = failures[:]
        if missing:
            details.append("Fehlende/unvollstaendige Modelle: " + ", ".join(missing))
        raise RuntimeError("Modell-Download unvollstaendig. " + " | ".join(details))

    print_msg("\nAlle angeforderten Modelle sind vollstaendig vorhanden.", style="bold blue")
