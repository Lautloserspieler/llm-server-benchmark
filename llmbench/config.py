from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .bootstrap import BOOTSTRAP_GPU_LAYERS_MARKER

# Werte, die das Messergebnis beeinflussen. Nur diese gehen in den
# Konfigurations-Fingerabdruck ein, der zwei Serverlaeufe vergleichbar macht.
FINGERPRINT_KEYS = (
    "repetitions",
    "batch_size",
    "ubatch_size",
    "flash_attention",
    "cache_type_k",
    "cache_type_v",
    "prompt_tokens",
    "generation_tokens",
    "context_depths",
    "long_context_prompt_tokens",
    "long_context_generation_tokens",
)

VALID_FLASH_ATTENTION = {"auto", "on", "off", "0", "1"}

# Unterstuetzte Mess-Backends. Ein Tippfehler soll sofort bei validate_config()
# auffallen und nicht erst mitten im Lauf.
VALID_BACKENDS = ("llama_cpp", "vllm", "ollama", "sglang")
DEFAULT_VLLM_IMAGE = "vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34"
DEFAULT_OLLAMA_IMAGE = "ollama/ollama:0.40.13@sha256:b2f0122c476bc9fe7ce679d8bb4bd555351e25e2554eefb156f61cb0a89cf429"
DEFAULT_SGLANG_IMAGE = "lmsysorg/sglang:v1.0.0@sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97"

class ProjectConfig(BaseModel):
    name: str = "LLM Server Benchmark"
    server_name: str | None = None
    output_dir: str = "results"
    language: str = "de"
    hash_models: bool = True
    hash_tools: bool = True

class ToolsConfig(BaseModel):
    llama_bench: str = "llama-bench"
    llama_server: str = "llama-server"
    # Default so gewaehlt, dass bestehende Konfigurationen ohne diesen
    # Schluessel unveraendert weiterlaufen.
    backend: str = "llama_cpp"
    vllm_image: str = DEFAULT_VLLM_IMAGE
    ollama_image: str = DEFAULT_OLLAMA_IMAGE
    sglang_image: str = DEFAULT_SGLANG_IMAGE

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v):
        if v not in VALID_BACKENDS:
            raise ValueError(
                f"Ungueltiges Backend: {v!r}. Erlaubt: " + ", ".join(VALID_BACKENDS)
            )
        return v

class BenchmarkConfig(BaseModel):
    repetitions: int = Field(default=5, ge=1)
    delay_seconds: float = 1.0
    batch_size: int = 2048
    ubatch_size: int = 512
    flash_attention: str = "auto"
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    resource_sample_interval: float = 0.5
    # Prozessnamen, die nicht als GPU-Fremdlast gemeldet werden ("*" = nie melden).
    ignore_gpu_processes: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=3600.0, gt=0)
    cpu_timeout_seconds: float = Field(default=7200.0, gt=0)
    gpu_timeout_seconds: float = Field(default=3600.0, gt=0)
    auto_tune: bool = False
    prompt_tokens: list[int] = Field(default_factory=lambda: [512, 4096, 8192])
    generation_tokens: list[int] = Field(default_factory=lambda: [128, 512])
    context_depths: list[int] = Field(default_factory=lambda: [0, 8192, 32768, 65536, 130000])
    long_context_prompt_tokens: int = 512
    long_context_generation_tokens: int = 128

    @field_validator("prompt_tokens", "generation_tokens", "context_depths")
    @classmethod
    def validate_token_lists(cls, v):
        if not v:
            raise ValueError("Liste darf nicht leer sein")
        if any(not isinstance(x, int) or x < 0 for x in v):
            raise ValueError("Alle Eintraege muessen nicht-negative ganze Zahlen sein")
        return v

    @field_validator("flash_attention", mode="before")
    @classmethod
    def validate_flash_attention(cls, v):
        # Das Web-UI schickte frueher das Boolean False statt "off"; ohne diese
        # Normalisierung vor der Pydantic-Typpruefung scheitert die Validierung.
        return normalize_flash_attention(v)

class QualityGateTestConfig(BaseModel):
    prompt: str
    expected_regex: str | None = None
    max_tokens: int = 50

class QualityGateConfig(BaseModel):
    enabled: bool = True
    tests: list[QualityGateTestConfig] = Field(default_factory=list)

VALID_ENDPOINT_LOAD_MODES = ("closed_loop", "constant_rate", "poisson", "trace_replay")


class SloConfig(BaseModel):
    ttft_s_max: float | None = Field(default=None, ge=0)
    tpot_s_max: float | None = Field(default=None, ge=0)
    e2e_s_max: float | None = Field(default=None, ge=0)
    success_rate_min: float | None = Field(default=None, ge=0.0, le=1.0)


class EndpointConfig(BaseModel):
    enabled: bool = False
    auto_start: bool = True
    base_url: str = "http://127.0.0.1:8080"
    api_key: str | None = None
    context_size: int = 32768
    parallel_slots: int = 8
    concurrency: list[int] = Field(default_factory=lambda: [1, 2, 4, 8])
    requests_per_level: int = 8
    warmup_requests: int = 2
    max_tokens: int = 256
    temperature: float = 0.0
    seed: int = 42
    ignore_eos: bool = True
    timeout_seconds: int = 600
    startup_timeout_seconds: int = 300
    prompt: str = (
        "Erklaere in einem technisch praezisen Absatz, warum reproduzierbare "
        "Benchmarks fuer lokale LLM-Server wichtig sind."
    )
    dataset_path: str | None = None
    chat_format: bool = False
    load_mode: str = "closed_loop"
    arrival_rates_rps: list[float] = Field(default_factory=list)
    requests_per_rate: int | None = Field(default=None, ge=1)
    max_concurrency: int | None = Field(default=None, ge=1)
    max_queue: int = Field(default=0, ge=0)
    saturation_lag_s: float = Field(default=0.05, ge=0)
    trace_path: str | None = None
    trace_tolerance_s: float = Field(default=0.05, ge=0)
    trace_faults: dict[str, float] | None = None
    slo: SloConfig | None = None
    tokenizer_path: str | None = None
    tokenizer_add_special: bool = False
    allowed_special_overhead: int = Field(default=0, ge=0)
    collect_token_times: bool = False

    @field_validator("concurrency")
    @classmethod
    def validate_concurrency(cls, v):
        if not v:
            raise ValueError("concurrency-Liste darf nicht leer sein")
        if any(not isinstance(x, int) or x < 1 for x in v):
            raise ValueError("Alle concurrency-Werte muessen ganze Zahlen >= 1 sein")
        return v

    @field_validator("load_mode")
    @classmethod
    def validate_load_mode(cls, v):
        if v not in VALID_ENDPOINT_LOAD_MODES:
            raise ValueError(
                f"Ungueltiger endpoint.load_mode: {v!r}. Erlaubt: "
                + ", ".join(VALID_ENDPOINT_LOAD_MODES)
            )
        return v

    @field_validator("arrival_rates_rps")
    @classmethod
    def validate_arrival_rates(cls, v):
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or x <= 0 for x in v):
            raise ValueError("Alle arrival_rates_rps-Werte muessen Zahlen > 0 sein")
        return [float(x) for x in v]

    @model_validator(mode="after")
    def validate_load_settings(self):
        if self.load_mode in ("constant_rate", "poisson") and not self.arrival_rates_rps:
            raise ValueError(f"endpoint.load_mode='{self.load_mode}' benoetigt arrival_rates_rps")
        if self.load_mode == "trace_replay" and not self.trace_path:
            raise ValueError("endpoint.load_mode='trace_replay' benoetigt trace_path")
        return self

class SoakConfig(BaseModel):
    # Startet einen CPU-Only- und einen GPU-Server gleichzeitig und haelt sie
    # ueber laengere Zeit unter Dauerlast, um Throttling durch Temperatur
    # sichtbar zu machen - anders als die kurzen pp/tg-Tests, die abgeschlossen
    # sind, bevor die Hardware ueberhaupt ins thermische Gleichgewicht kommt.
    enabled: bool = True
    cpu_profile: str | None = None
    gpu_profile: str | None = None
    host: str = "127.0.0.1"
    cpu_port: int = 8090
    gpu_port: int = 8091
    duration_short_seconds: int = Field(default=300, gt=0)
    duration_long_seconds: int = Field(default=1800, gt=0)
    sample_interval_seconds: float = 2.0
    concurrency: int = Field(default=2, ge=1)
    cpu_concurrency: int = Field(default=1, ge=1)
    gpu_concurrency: int | None = Field(default=None, ge=1)
    request_timeout_seconds: float = Field(default=300.0, gt=0)
    cpu_request_timeout_seconds: float | None = Field(default=None, gt=0)
    gpu_request_timeout_seconds: float | None = Field(default=None, gt=0)
    thread_partition_enabled: bool = True
    cpu_thread_fraction: float = Field(default=0.75, gt=0.0, lt=1.0)
    cpu_threads: int | None = Field(default=None, ge=1)
    gpu_threads: int | None = Field(default=None, ge=1)
    max_tokens: int = 256
    temperature: float = 0.0
    seed: int = 42
    context_size: int = 8192
    startup_timeout_seconds: int = 300
    # Ab diesem Rueckgang der Tokens/s zwischen erstem und letztem Fuenftel
    # der Laufzeit gilt Throttling als wahrscheinlich.
    throttle_tps_drop_fraction: float = Field(default=0.15, gt=0, lt=1)
    prompt: str = (
        "Beschreibe in mehreren Absaetzen, wie moderne GPUs und CPUs bei "
        "Dauerlast thermisch geregelt werden."
    )

class PerformanceConfig(BaseModel):
    # Volle Leistung: Energiesparmodi und Power-Limits von CPU und GPU aus
    # (siehe llmbench/performance.py). Standardmaessig immer an und auch nach
    # dem Lauf aktiv; `llmbench performance off` stellt den alten Zustand her.
    enabled: bool = True
    restore_after_run: bool = False
    use_sudo: bool = True

class ProfileConfig(BaseModel):
    name: str
    gpu_layers: int
    # Durchreichefelder fuer Container-Backends. llama.cpp-Profile lassen sie
    # einfach weg; sie sind dort None und werden nie ausgewertet.
    tensor_parallel_size: int | None = None
    quantization: str | None = None
    gpu_memory_utilization: float | None = None
    dtype: str | None = None
    ollama_num_ctx: int | None = None
    ollama_num_gpu: int | None = None

class ModelConfig(BaseModel):
    name: str
    path: str
    profiles: list[ProfileConfig]
    quality_gate: QualityGateConfig | None = None
    notes: str | None = None
    endpoint: dict | None = None

class RootConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    endpoint: EndpointConfig = Field(default_factory=EndpointConfig)
    soak: SoakConfig = Field(default_factory=SoakConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    models: list[ModelConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_names(self):
        # Zwei Modelle oder Profile mit gleichem Namen ueberschreiben sich
        # gegenseitig im Ergebnisordner, siehe README "Reproduzierbarkeit".
        issues: list[str] = []
        seen_models: dict[str, int] = {}
        for model in self.models:
            seen_models[model.name] = seen_models.get(model.name, 0) + 1
        duplicate_models = sorted(name for name, count in seen_models.items() if count > 1)
        if duplicate_models:
            issues.append("Doppelte Modellnamen: " + ", ".join(duplicate_models))

        for model in self.models:
            seen_profiles: dict[str, int] = {}
            for profile in model.profiles:
                key = profile.name.lower()
                seen_profiles[key] = seen_profiles.get(key, 0) + 1
            duplicates = sorted(name for name, count in seen_profiles.items() if count > 1)
            if duplicates:
                issues.append(
                    f"Profilnamen des Modells '{model.name}' sind nicht eindeutig: "
                    + ", ".join(duplicates)
                )

        if issues:
            raise ValueError("; ".join(issues))
        return self

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {
        "name": "LLM Server Benchmark",
        "server_name": None,
        "output_dir": "results",
        "hash_models": True,
        "hash_tools": True,
    },
    "tools": {
        "llama_bench": "llama-bench",
        "llama_server": "llama-server",
        "backend": "llama_cpp",
        "vllm_image": DEFAULT_VLLM_IMAGE,
        "ollama_image": DEFAULT_OLLAMA_IMAGE,
        "sglang_image": DEFAULT_SGLANG_IMAGE,
    },
    "benchmark": {
        "repetitions": 5,
        "delay_seconds": 1,
        "batch_size": 2048,
        "ubatch_size": 512,
        "flash_attention": "auto",
        "cache_type_k": "f16",
        "cache_type_v": "f16",
        "resource_sample_interval": 0.5,
        "ignore_gpu_processes": [],
        "timeout_seconds": 3600,
        "cpu_timeout_seconds": 7200,
        "gpu_timeout_seconds": 3600,
        "prompt_tokens": [512, 4096, 8192],
        "generation_tokens": [128, 512],
        "context_depths": [0, 8192, 32768, 65536, 130000],
        "long_context_prompt_tokens": 512,
        "long_context_generation_tokens": 128,
    },
    "endpoint": {
        "enabled": False,
        "auto_start": True,
        "base_url": "http://127.0.0.1:8080",
        "api_key": None,
        "context_size": 32768,
        "parallel_slots": 8,
        "concurrency": [1, 2, 4, 8],
        "requests_per_level": 8,
        "warmup_requests": 2,
        "max_tokens": 256,
        "temperature": 0.0,
        "seed": 42,
        "ignore_eos": True,
        "timeout_seconds": 600,
        "startup_timeout_seconds": 300,
        "prompt": (
            "Erklaere in einem technisch praezisen Absatz, warum reproduzierbare "
            "Benchmarks fuer lokale LLM-Server wichtig sind."
        ),
        "dataset_path": None,
        "chat_format": False,
    },
    "soak": {
        "enabled": True,
        "cpu_profile": None,
        "gpu_profile": None,
        "host": "127.0.0.1",
        "cpu_port": 8090,
        "gpu_port": 8091,
        "duration_short_seconds": 300,
        "duration_long_seconds": 1800,
        "sample_interval_seconds": 2.0,
        "concurrency": 2,
        "cpu_concurrency": 1,
        "gpu_concurrency": None,
        "request_timeout_seconds": 300,
        "cpu_request_timeout_seconds": None,
        "gpu_request_timeout_seconds": None,
        "thread_partition_enabled": True,
        "cpu_thread_fraction": 0.75,
        "cpu_threads": None,
        "gpu_threads": None,
        "max_tokens": 256,
        "temperature": 0.0,
        "seed": 42,
        "context_size": 8192,
        "startup_timeout_seconds": 300,
        "throttle_tps_drop_fraction": 0.15,
        "prompt": (
            "Beschreibe in mehreren Absaetzen, wie moderne GPUs und CPUs bei "
            "Dauerlast thermisch geregelt werden."
        ),
    },
    "performance": {
        "enabled": True,
        "restore_after_run": False,
        "use_sudo": True,
    },
    "models": [],
}

def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge override in base. Verschachtelte Dicts werden kopiert, nie geteilt."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

def default_config() -> dict[str, Any]:
    return copy.deepcopy(DEFAULT_CONFIG)

def load_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {} if p.exists() else {}
    if not isinstance(raw, dict):
        raw = {}
    raw = dict(raw)
    markers = raw.pop(BOOTSTRAP_GPU_LAYERS_MARKER, None)
    cfg_dict = deep_merge(DEFAULT_CONFIG, raw)

    # Nur ein in der Datei ausdruecklich gesetztes project.language ueberschreibt
    # die beim Start gewaehlte Sprache (LLMBENCH_LANG bzw. .runtime/language).
    from llmbench.i18n import current_language, detect_language, set_language
    explicit = ((raw.get("project") or {}) if isinstance(raw, dict) else {}).get("language")
    set_language(explicit or detect_language(p.parent))
    cfg_dict.setdefault("project", {})["language"] = current_language()

    # Keine Validierung hier: ein ungueltiges RootConfig(**cfg_dict) wuerde mit
    # einer rohen ValidationError abbrechen. validate_config() liefert
    # stattdessen lesbare Fehlermeldungen; der Aufrufer (cli.py) ruft es
    # unmittelbar nach load_config() auf.
    cfg_dict["_config_path"] = str(p.resolve())
    cfg_dict["_config_dir"] = str(p.resolve().parent)
    # Preserve evidence from the unmerged document.  Once DEFAULT_CONFIG has
    # been merged, equal scalar values cannot tell a user request from a
    # supplied default.
    defaulted: set[tuple[str, str]] = set()
    profiles_by_key: dict[tuple[str, str], Any] = {}
    for model in raw.get("models") or []:
        if not isinstance(model, dict):
            continue
        model_name = str(model.get("name") or "")
        for profile in model.get("profiles") or []:
            if isinstance(profile, dict):
                profiles_by_key[(model_name, str(profile.get("name") or ""))] = profile.get("gpu_layers")
    if isinstance(markers, list):
        for marker in markers:
            if not isinstance(marker, dict) or type(marker.get("gpu_layers")) is not int:
                continue
            key = (str(marker.get("model") or ""), str(marker.get("profile") or ""))
            # The marker only describes a bootstrap default when every part still
            # matches the raw profile. A hand-edited or stale record is ignored.
            if profiles_by_key.get(key) == marker["gpu_layers"] and type(profiles_by_key.get(key)) is int:
                defaulted.add(key)

    origins: dict[tuple[str, str], Any] = {}
    for model in raw.get("models") or []:
        if not isinstance(model, dict):
            continue
        for profile in model.get("profiles") or []:
            if isinstance(profile, dict) and "gpu_layers" in profile:
                key = (str(model.get("name") or ""), str(profile.get("name") or ""))
                origins[key] = "defaulted" if key in defaulted else "requested"
    cfg_dict["_gpu_layers_origins"] = origins
    return cfg_dict

def public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Konfiguration ohne interne Felder und ohne Geheimnisse, fuer Ergebnisdateien."""
    from .utils import redact_secrets

    out = {k: copy.deepcopy(v) for k, v in cfg.items() if not k.startswith("_")}
    return redact_secrets(out)

# Zeit-Presets für die Benchmark-Dauer
DURATION_PRESETS = {
    "short": {
        "repetitions": 2,
        "cpu_timeout_seconds": 3600,
        "prompt_tokens": [512, 4096],
        "generation_tokens": [128],
        "context_depths": [0, 8192],
    },
    "medium": {
        "repetitions": 5,
        "cpu_timeout_seconds": 7200,
        "prompt_tokens": [512, 4096, 8192],
        "generation_tokens": [128, 512],
        "context_depths": [0, 8192, 32768, 65536, 130000],
    },
    "long": {
        "repetitions": 10,
        "cpu_timeout_seconds": 14400,
        "prompt_tokens": [512, 4096, 8192, 16384, 32768],
        "generation_tokens": [128, 512, 1024],
        "context_depths": [0, 8192, 32768, 65536, 131072, 262144],
    },
}

def apply_duration_preset(cfg: dict[str, Any], duration: str) -> dict[str, Any]:
    """Übersteuert Benchmark-Parameter basierend auf einem Zeit-Preset (short, medium, long)."""
    preset = DURATION_PRESETS.get(duration.lower())
    if not preset:
        raise ValueError(f"Ungültige Dauer: {duration}. Erlaubt: short, medium, long")

    # Mergen in den benchmark-Teil der Konfiguration
    cfg["benchmark"] = deep_merge(cfg.get("benchmark", {}), preset)
    return cfg

def normalize_flash_attention(value: Any) -> str:
    """llama.cpp erwartet auto/on/off. Booleans aus dem Web-UI sicher abbilden."""
    if value is True:
        return "on"
    if value is False:
        return "off"
    text = str(value).strip().lower()
    if text in {"true", "yes", "1", "on", "enabled"}:
        return "on"
    if text in {"false", "no", "0", "off", "disabled"}:
        return "off"
    if text == "auto":
        return "auto"
    raise ValueError(
        f"Ungueltiger Wert fuer flash_attention: {value!r}. Erlaubt: auto, on, off."
    )

def config_fingerprint(bench_cfg: dict[str, Any]) -> str:
    """Stabiler Hash ueber genau die Einstellungen, die das Ergebnis beeinflussen."""
    payload = {}
    for key in FINGERPRINT_KEYS:
        value = bench_cfg.get(key)
        if key == "flash_attention":
            try:
                value = normalize_flash_attention(value)
            except ValueError:
                value = str(value)
        payload[key] = value
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

def save_example(path: str | Path) -> None:
    from .utils import write_text_atomic

    write_text_atomic(
        path,
        yaml.safe_dump(DEFAULT_CONFIG, sort_keys=False, allow_unicode=True),
        mode=0o600,
    )

def resolve_path(value: str, cfg: dict[str, Any]) -> str:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    p = Path(expanded)
    if p.is_absolute():
        return str(p)
    base = cfg.get("_config_dir") or os.getcwd()
    return str((Path(base) / p).resolve())

def is_runtime_model_ref(raw: str, cfg: dict[str, Any], backend: str) -> bool:
    """True if ``raw`` is a runtime/hub reference (``llama3.2:3b``, ``org/model``).

    Only non-llama.cpp backends accept those. A relative value that exists as a
    file below the config directory (not the CWD) is a local path instead.
    Shared by ``runner._model_meta`` and ``stress.base.resolve_model_ref``.
    """
    raw = str(raw)
    if (
        backend == "llama_cpp"
        or Path(raw).is_absolute()
        or raw.startswith((".", "~"))
        or "\\" in raw
    ):
        return False
    return not Path(resolve_path(raw, cfg)).exists()


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """Prueft die Konfiguration auf Fehler. Nutzt intern Pydantic fuer die Validierung."""
    try:
        RootConfig(**cfg)
        return []
    except ValidationError as exc:
        errors = []
        for error in exc.errors():
            loc = ".".join(str(x) for x in error["loc"])
            msg = error["msg"]
            errors.append(f"{loc}: {msg}")
        return errors
