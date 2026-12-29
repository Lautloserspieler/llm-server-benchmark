"""Zeilen des Abschnitts "Nachweis der Testbedingungen", gemeinsam fuer alle Berichte."""

from __future__ import annotations

from typing import Any

from . import gpu_backend
from .i18n import _

# Includes TGI only for reading historical result files; no runtime adapter.
CONTAINER_BACKENDS = ("ollama", "vllm", "sglang", "tgi")


def _gpu_rows(hardware: dict[str, Any]) -> list[tuple[str, Any]]:
    """GPU, driver and CUDA versions: without them runs on different machines are not comparable."""
    rows: list[tuple[str, Any]] = []
    cuda = hardware.get("cuda") or {}
    for gpu in hardware.get("gpus") or []:
        parts = [str(gpu.get("name") or "?")]
        if gpu.get("driver_version"):
            parts.append(_("Treiber {v}").format(v=gpu["driver_version"]))
        if gpu.get("compute_cap"):
            parts.append(f"sm_{str(gpu['compute_cap']).replace('.', '')}")
        rows.append((f"GPU {gpu.get('index', 0)}", ", ".join(parts)))
    if cuda.get("driver_cuda_version"):
        rows.append((_("CUDA (Treiber)"), cuda["driver_cuda_version"]))
    if cuda.get("nvcc_version"):
        rows.append((_("CUDA-Toolkit (nvcc)"), cuda["nvcc_version"]))
    return rows


def condition_rows(summary: dict[str, Any]) -> list[tuple[str, str]]:
    """Backend-passende Testbedingungen.

    Batch/UBatch, Flash Attention, KV-Cache-Typ und der llama.cpp-Build sind nur
    bei llama.cpp Einstellungen, die llmbench selbst setzt. Bei Ollama, vLLM und
    TGI wuerden sie falsche Bedingungen nahelegen und werden daher ersetzt.
    """
    tools = summary.get("tools") or {}
    cfg = (summary.get("config") or {}).get("benchmark") or {}
    backend = str(summary.get("backend") or "llama_cpp")

    rows: list[tuple[str, Any]] = [
        (_("Konfigurations-Fingerabdruck"), summary.get("config_fingerprint")),
        (_("llmbench-Version"), summary.get("llmbench_version")),
    ]

    rows += _gpu_rows(summary.get("hardware") or {})

    if backend in CONTAINER_BACKENDS:
        info = tools.get(backend) or {}
        digest = str(info.get("digest") or "")
        rows += [
            (_("Backend"), backend),
            (_("Container-Image"), info.get("image") or _("unbekannt")),
            (_("Image-Digest"), digest[:19] if digest else _("unbekannt")),
            (_("Wiederholungen"), cfg.get("repetitions")),
            (
                _("Backend-Einstellungen"),
                _("Standardwerte des Backends (Batch, Flash Attention und KV-Cache setzt llmbench hier nicht)"),
            ),
        ]
    else:
        binary = (tools.get("llama_bench") or {}).get("binary") or {}
        rows += [
            (_("llama.cpp-Build"), ", ".join(tools.get("llama_cpp_build_ids") or []) or _("unbekannt")),
            (_("GPU-API (llama.cpp)"), gpu_backend.label(tools)),
            (_("llama-bench SHA256"), (binary.get("sha256") or _("nicht berechnet"))[:48]),
            (_("Wiederholungen"), cfg.get("repetitions")),
            (_("Batch / UBatch"), f"{cfg.get('batch_size')} / {cfg.get('ubatch_size')}"),
            (_("Flash Attention"), cfg.get("flash_attention")),
            (_("KV-Cache K/V"), f"{cfg.get('cache_type_k')} / {cfg.get('cache_type_v')}"),
        ]
    return [(label, "—" if value is None else str(value)) for label, value in rows]
