from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import httpx
from typing import Any

from .base import BenchmarkBackend
from .capabilities import BackendCapabilities
from ..capacity import CapacityLimitError, current_hardware, profile_vram_issue_for_path, total_gpu_vram_bytes
from ..endpoint import (
    start_llama_server,
    stop_llama_server,
    wait_health,
)
from ..llama_bench import run_llama_bench
from ..kv_cache import KvCacheObservation
from ..utils import auth_headers, file_fingerprint, human_bytes


VRAM_RELEASE_TIMEOUT_SECONDS = 12.0
VRAM_RELEASE_TOLERANCE_MIB = 96.0


def parse_llama_kv_cache_output(stdout: str, stderr: str, *, phase: str = "benchmark") -> list[KvCacheObservation]:
    """Parse only explicit llama.cpp JSON/log values from captured output.

    ``llama-bench`` normally reports JSON rows (including ``type_k``/``type_v``
    and build identity).  A few stable runtime log forms are accepted as a
    fallback.  Command arguments are deliberately not an input here.
    """
    observations: list[KvCacheObservation] = []
    texts = [stdout, stderr]
    for text in texts:
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError):
            decoded = None
        rows = decoded if isinstance(decoded, list) else [decoded] if isinstance(decoded, dict) else []
        for row in rows:
            if not isinstance(row, dict):
                continue
            for source_key, field in (("type_k", "k_dtype"), ("type_v", "v_dtype")):
                value = row.get(source_key)
                if isinstance(value, str) and value:
                    observations.append(KvCacheObservation(field, value, method="backend_log_parsing", provider="llama.cpp", phase=phase))
            commit = row.get("build_commit")
            if isinstance(commit, str) and commit.strip():
                observations.append(KvCacheObservation("runtime_version", commit, method="backend_log_parsing", provider="llama.cpp", phase=phase))
            build_number = row.get("build_number")
            if isinstance(build_number, int) and not isinstance(build_number, bool) and build_number >= 0:
                observations.append(KvCacheObservation(
                    "build_number", build_number, method="backend_log_parsing", provider="llama.cpp",
                    phase=phase, backend_detail_key="build_number",
                ))
    # Fixture-backed explicit forms.  Do not infer these values from -c/-ctk/-ctv.
    joined = "\n".join(texts)
    patterns = (
        (r"(?:n_ctx_per_seq|context per sequence)\s*[=:]\s*(\d+)", "effective_max_context", "tokens"),
        (r"KV cache size\s*[=:]\s*(\d+)\s*(?:tokens|cells)", "token_capacity", "tokens"),
    )
    for pattern, field, unit in patterns:
        for match in re.finditer(pattern, joined, flags=re.IGNORECASE):
            observations.append(KvCacheObservation(field, int(match.group(1)), unit=unit, method="backend_log_parsing", provider="llama.cpp", phase=phase))
    return observations


def _available_cpu_threads() -> int:
    """Return the logical CPUs that this process is actually allowed to use.

    On Linux ``os.cpu_count()`` can include CPUs hidden by taskset/cgroups.  The
    scheduler affinity is therefore the best source for CPU-only benchmark
    profiles.  psutil is a fallback for platforms without sched_getaffinity.
    """
    # This Linux-only API is resolved dynamically so portable type checks pass.
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    with contextlib.suppress(AttributeError, OSError):
        if callable(sched_getaffinity):
            affinity = sched_getaffinity(0)
            if affinity:
                return len(affinity)

    with contextlib.suppress(Exception):
        import psutil

        affinity = psutil.Process().cpu_affinity()
        if affinity:
            return len(affinity)

    return max(1, int(os.cpu_count() or 1))


def _is_cpu_profile(profile: dict[str, Any]) -> bool:
    try:
        return int(profile.get("gpu_layers", -1)) == 0
    except (TypeError, ValueError):
        return False


def _is_gpu_profile(profile: dict[str, Any]) -> bool:
    value = profile.get("gpu_layers", -1)
    return str(value).strip().lower() not in {"0", "none"}


def _runtime_profile(profile: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create the profile that is passed to llama.cpp.

    Only settings that can be resolved without changing benchmark semantics are
    adjusted here. In particular, an oversized Full-GPU profile is *not*
    converted to ``gpu_layers='auto'``: llama-bench expects a numeric ``-ngl``
    value and recent builds reject the string ``auto``. Capacity handling is
    therefore performed explicitly by the backend before launching llama.cpp.
    """
    runtime = dict(profile)
    adjustments: list[dict[str, Any]] = []

    threads = runtime.get("threads", "auto")
    if _is_cpu_profile(runtime) and threads in (None, "auto", -1, "-1"):
        resolved = _available_cpu_threads()
        runtime["threads"] = resolved
        adjustments.append({
            "type": "cpu_threads",
            "requested": threads,
            "effective": resolved,
            "reason": "CPU-only benchmark uses all logical CPUs allowed by the OS affinity mask.",
        })

    return runtime, adjustments


def _capacity_adjustment(
    profile: dict[str, Any],
    reason: str,
    *,
    attempted: bool = False,
) -> dict[str, Any]:
    return {
        "type": "capacity_preflight",
        "requested": profile.get("gpu_layers", -1),
        "effective": "attempted_oversized_gpu" if attempted else None,
        "reason": reason,
    }


def _strict_capacity_issue(model_path: str, profile: dict[str, Any]) -> str | None:
    """Run the normal VRAM preflight even when overload mode bypasses it."""
    strict_profile = dict(profile)
    strict_profile.pop("allow_oversized_gpu", None)
    return profile_vram_issue_for_path(model_path, strict_profile)


def _vram_overflow_warning(model_path: str) -> str:
    """Hinweis, dass Teile des Modells ausserhalb des VRAM liegen koennen."""
    size = file_fingerprint(model_path, with_hash=False).get("size_bytes")
    vram = total_gpu_vram_bytes(current_hardware())
    detail = ""
    if size and vram:
        detail = f" (Modell {human_bytes(int(size))}, VRAM {human_bytes(vram)})"
    return (
        f"VRAM-Ueberlauf{detail}: Gewichte oder KV-Cache liegen vermutlich teilweise im "
        "Shared Memory bzw. Arbeitsspeicher. Die Werte sind nicht mit reinen "
        "VRAM-Laeufen vergleichbar; deutlich niedrigere Token-Raten sind zu erwarten."
    )


def _looks_like_capacity_failure(result: dict[str, Any]) -> bool:
    if result.get("status") == "timeout":
        return True
    text = " ".join(
        str(result.get(key) or "")
        for key in ("error", "error_detail", "stderr_tail")
    ).lower()
    # Ein Modell, das der Build nicht versteht (neue Architektur oder neuer Tokenizer), ist
    # kein Speicherproblem und muss als echter Fehler mit der echten Meldung erscheinen.
    incompatible = (
        "unknown pre-tokenizer",
        "unknown model architecture",
        "error loading model vocabulary",
        "error loading model architecture",
        "unsupported model",
    )
    if any(marker in text for marker in incompatible):
        return False
    markers = (
        "failed to load model",
        "out of memory",
        "cuda out of memory",
        "failed to allocate",
        "allocation failed",
        "insufficient memory",
        "not enough memory",
    )
    return any(marker in text for marker in markers)


def _nvidia_vram_used_mib() -> float | None:
    """Return aggregate NVIDIA VRAM usage, or None when nvidia-smi is absent."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        cp = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if cp.returncode != 0:
        return None

    values: list[float] = []
    for line in (cp.stdout or "").splitlines():
        text = line.strip().split()[0] if line.strip() else ""
        with contextlib.suppress(ValueError):
            values.append(float(text))
    return sum(values) if values else None


def _wait_for_vram_release(baseline_mib: float | None) -> None:
    """Wait briefly until CUDA allocations from the previous run are gone.

    llama.cpp processes normally release VRAM immediately at exit, but on Linux
    the NVIDIA driver can report the old allocation for a short moment. Starting
    the next model in that window can make its memory-fit decision too small.
    """
    if baseline_mib is None:
        return

    deadline = time.monotonic() + VRAM_RELEASE_TIMEOUT_SECONDS
    target = baseline_mib + VRAM_RELEASE_TOLERANCE_MIB
    stable_samples = 0
    while time.monotonic() < deadline:
        current = _nvidia_vram_used_mib()
        if current is None:
            return
        if current <= target:
            stable_samples += 1
            if stable_samples >= 2:
                return
        else:
            stable_samples = 0
        time.sleep(0.25)


class LlamaCppBackend(BenchmarkBackend):
    """Implementation of the benchmark backend for llama.cpp."""

    capabilities = BackendCapabilities(
        endpoint=True,
        streaming=True,
        concurrency=True,
        long_context=True,
        kv_cache_observation=True,
        oom_probe=True,
        quantization=True,
        multi_model=True,
    )

    def __init__(self, llama_bench_exe: str, llama_server_exe: str):
        self.llama_bench_exe = llama_bench_exe
        self.llama_server_exe = llama_server_exe
        self._kv_artifacts: set[Path] = set()
        self._kv_profile_dir: Path | None = None

    def run_benchmark(
        self,
        model_path: str,
        profile: dict[str, Any],
        kind: str,
        out_dir: Path,
        bench_cfg: dict[str, Any],
        on_progress=None,
    ) -> dict[str, Any]:
        profile_dir = Path(out_dir)
        if self._kv_profile_dir != profile_dir:
            # Profile directories are normally unique.  Explicitly reset when
            # a backend object is reused so old artifacts are never collected.
            self._kv_profile_dir = profile_dir
            self._kv_artifacts = set()
        capacity_issue = profile_vram_issue_for_path(model_path, profile)
        if capacity_issue:
            return {
                "kind": kind,
                "status": "skipped_capacity",
                "error": capacity_issue,
                "runtime_adjustments": [_capacity_adjustment(profile, capacity_issue)],
            }

        strict_capacity_issue = _strict_capacity_issue(model_path, profile)
        overload_attempt = bool(profile.get("allow_oversized_gpu") and strict_capacity_issue)

        runtime_profile, adjustments = _runtime_profile(profile)
        baseline_mib = _nvidia_vram_used_mib() if _is_gpu_profile(runtime_profile) else None
        try:
            result = run_llama_bench(
                self.llama_bench_exe,
                model_path,
                bench_cfg,
                runtime_profile,
                kind,
                out_dir,
                on_progress=on_progress,
            )
        finally:
            _wait_for_vram_release(baseline_mib)

        artifact = Path(out_dir) / f"raw_{kind}.json"
        if artifact.is_file():
            self._kv_artifacts.add(artifact)

        if overload_attempt and _looks_like_capacity_failure(result):
            original_status = result.get("status")
            result = dict(result)
            result["status"] = "skipped_capacity"
            result["overload_original_status"] = original_status
            result["overload_attempted"] = True
            result["error"] = (
                "GPU-Overload wurde bewusst versucht, konnte das Modell aber nicht "
                "innerhalb der verfuegbaren VRAM-/Unified-Memory-Grenzen laden oder "
                "abschliessen. " + str(strict_capacity_issue)
            )
            adjustments.append(
                _capacity_adjustment(profile, str(strict_capacity_issue), attempted=True)
            )
        elif overload_attempt:
            result = dict(result)
            result["overload_attempted"] = True
            warnings = list(result.get("warnings") or [])
            warnings.append(
                "GPU-Overload-Modus aktiv: Das Modell ueberschreitet den konservativen "
                "VRAM-Preflight, der erzwungene Versuch war jedoch erfolgreich."
            )
            # Modellgroesse und VRAM im Text: Der Runner entfernt gleichlautende
            # Warnungen ueber Modelle hinweg, der Hinweis ging sonst beim zweiten
            # Modell verloren.
            warnings.append(_vram_overflow_warning(model_path))
            result["vram_overflow"] = True
            result["warnings"] = warnings
            adjustments.append(
                _capacity_adjustment(profile, str(strict_capacity_issue), attempted=True)
            )

        if adjustments:
            result = dict(result)
            result["runtime_adjustments"] = adjustments
        return result

    def collect_kv_cache_observations(
        self,
        model_path: str,  # noqa: ARG002
        profile: dict[str, Any],  # noqa: ARG002
        bench_cfg: dict[str, Any],  # noqa: ARG002
        out_dir: Path,
        phase: str,
    ) -> list[KvCacheObservation]:
        if phase != "benchmark":
            return []
        observations: list[KvCacheObservation] = []
        # Only paths recorded by this instance/profile are read.  A skipped
        # launch may leave an older raw_*.json at out_dir and must not borrow it.
        for artifact in sorted(self._kv_artifacts):
            if artifact.parent != Path(out_dir):
                continue
            try:
                raw = json.loads(artifact.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            observations.extend(parse_llama_kv_cache_output(
                str(raw.get("stdout") or ""), str(raw.get("stderr") or ""), phase=phase,
            ))
        return observations

    def start_server(
        self,
        model_path: str,
        profile: dict[str, Any],
        endpoint_cfg: dict[str, Any],
        bench_cfg: dict[str, Any],
        log_path: Path,
    ) -> tuple[Any, str]:
        capacity_issue = profile_vram_issue_for_path(model_path, profile)
        if capacity_issue:
            raise CapacityLimitError(capacity_issue)

        runtime_profile, adjustments = _runtime_profile(profile)
        baseline_mib = _nvidia_vram_used_mib() if _is_gpu_profile(runtime_profile) else None
        proc, command = start_llama_server(
            self.llama_server_exe,
            model_path,
            runtime_profile,
            endpoint_cfg,
            bench_cfg,
            log_path,
        )
        # Popen accepts custom attributes; suppress errors for test doubles.
        with contextlib.suppress(Exception):
            proc._llmbench_vram_baseline_mib = baseline_mib  # type: ignore[attr-defined]
            proc._llmbench_runtime_adjustments = adjustments  # type: ignore[attr-defined]
        return proc, command

    def stop_server(self, proc: Any) -> None:
        baseline_mib = getattr(proc, "_llmbench_vram_baseline_mib", None)
        stop_llama_server(proc)
        _wait_for_vram_release(baseline_mib)

    def wait_health(
        self, base_url: str, timeout_s: float, headers: dict[str, str] | None = None, proc: Any = None
    ) -> float:
        return wait_health(base_url, timeout_s, headers, proc)

    async def probe_context(
        self,
        base_url: str,
        prompt_target: int,
        endpoint_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """Probe one llama.cpp context target through its native HTTP API."""
        chunk = "The quick brown fox jumps over the lazy dog. "
        repeats = max(1, int(prompt_target / 10))
        prompt = chunk * repeats + "\nSummarize the preceding text in one short sentence."
        timeout = float(endpoint_cfg.get("timeout_seconds", 600))
        headers = auth_headers(endpoint_cfg)
        payload = {
            "prompt": prompt,
            "n_predict": 32,
            "temperature": 0.0,
            "stream": False,
            "cache_prompt": False,
        }
        started = time.perf_counter()
        actual_tokens: int | None = None
        try:
            async with httpx.AsyncClient(headers=headers) as client:
                try:
                    response = await client.post(
                        base_url.rstrip("/") + "/tokenize",
                        json={"content": prompt, "add_special": False},
                        timeout=120,
                    )
                    response.raise_for_status()
                    tokens = response.json().get("tokens")
                    if isinstance(tokens, list):
                        actual_tokens = len(tokens)
                except Exception:
                    actual_tokens = None

                response = await client.post(
                    base_url.rstrip("/") + "/completion",
                    json=payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                return {
                    "ok": True,
                    "target_prompt_tokens": prompt_target,
                    "actual_prompt_tokens": actual_tokens,
                    "duration_seconds": time.perf_counter() - started,
                    "http_status": response.status_code,
                }
        except Exception as exc:
            return {
                "ok": False,
                "target_prompt_tokens": prompt_target,
                "actual_prompt_tokens": actual_tokens,
                "duration_seconds": time.perf_counter() - started,
                "error": str(exc),
            }
