from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path
from typing import Any

from llmbench.backends import backend_name, get_backend
from llmbench.backends.http_probe import CATEGORY_PROBE_ERROR, CATEGORY_STARTUP_FAILED
from llmbench.config import load_config
from llmbench.i18n import _
from llmbench.stress.base import require_capabilities, resolve_model_ref, select_stress_profile
from llmbench.utils import auth_headers, ensure_dir, print_err, print_msg, print_section, write_json


LEGACY_OOM_CONTEXTS = [4096, 8192, 16384, 32768, 65536, 96000, 130000]
DEFAULT_OOM_CONTEXTS = [
    4096,
    8192,
    16384,
    32768,
    65536,
    98304,
    131072,
    196608,
    262144,
    393216,
]


def _context_levels(cfg: dict) -> list[int]:
    stress_cfg = cfg.get("stress", {}) or {}
    configured = stress_cfg.get("oom_contexts")
    if configured:
        # Explicit 1024-token stages are required for Ollama qualification.
        # Keep the historical automatic sweep unchanged below.
        levels = [int(value) for value in configured if int(value) >= 1024]
        if levels == LEGACY_OOM_CONTEXTS:
            levels = list(DEFAULT_OOM_CONTEXTS)
    else:
        levels = [
            int(value)
            for value in cfg.get("benchmark", {}).get("context_depths", [])
            if int(value) >= 2048
        ]
        levels.extend(DEFAULT_OOM_CONTEXTS)
    return sorted(set(levels))


def _cleanup_failed_start(backend: Any, name: str, proc: Any) -> None:
    """Stop whatever a failed start left behind.

    ``start_server`` may raise after ``docker run`` succeeded, so ``proc`` is
    still None while the container lives. Container backends (vLLM/Ollama)
    fall back to their own container name when given None; llama.cpp has no
    process without a handle, so there is nothing to stop.
    """
    if proc is None and name == "llama_cpp":
        return
    with contextlib.suppress(Exception):
        backend.stop_server(proc)


async def _start_server(backend: Any, name: str, *args: Any) -> tuple[Any, str]:
    # Cancelling to_thread does not stop its worker. Keep its result alive so
    # a handle returned after cancellation can still be cleaned up.
    startup = asyncio.create_task(asyncio.to_thread(backend.start_server, *args))
    try:
        return await asyncio.shield(startup)
    except asyncio.CancelledError:
        # Stop an already created container, including while model import or
        # readiness is still blocking the worker. Then handle late creation.
        _cleanup_failed_start(backend, name, None)
        try:
            proc, _command = await startup
        except Exception:
            _cleanup_failed_start(backend, name, None)
        else:
            _cleanup_failed_start(backend, name, proc)
        raise


async def run_oom_stress(
    config_path: str = "benchmark.yaml", output_dir: str | Path | None = None,
    *, hardware_target: str = "both",
) -> int:
    """Ermittelt die praktische KV-/Kontextgrenze durch schrittweise Serverstarts."""
    cfg = load_config(config_path)
    if not cfg.get("models"):
        print_err(_("Keine Modelle in Konfiguration."))
        return 1

    model = cfg["models"][0]
    profiles = model.get("profiles") or []
    if not profiles:
        print_err(_("Das Modell besitzt kein Profil."))
        return 1

    default_out = Path(cfg.get("project", {}).get("output_dir", "results")) / "stress_oom"
    out_dir = ensure_dir(Path(output_dir) if output_dir is not None else default_out)

    backend = get_backend(cfg)
    name = backend_name(cfg)
    skipped = require_capabilities(
        backend,
        name,
        ("endpoint", "oom_probe"),
        workload="text.oom_probe",
        result_path=out_dir / "oom.json",
    )
    if skipped is not None:
        return skipped

    model_path = resolve_model_ref(model["path"], cfg, name)
    print_section(_("KV-Cache / Kontext-OOM-Stresstest"))
    print_msg(_("Modell: {name}").format(name=model["name"]))

    base_endpoint = dict(cfg.get("endpoint", {}))
    base_endpoint.update(model.get("endpoint", {}) or {})
    base_endpoint["parallel_slots"] = 1
    base_url = str(base_endpoint.get("base_url", "http://127.0.0.1:8080"))
    profile = select_stress_profile(model, hardware_target)
    if profile is None:
        print_err(_("Das Modell besitzt kein Profil fuer die gewaehlte Hardware."))
        return 2
    levels = _context_levels(cfg)
    if not levels:
        print_err(_("Keine Kontextstufen fuer den OOM-Test konfiguriert."))
        return 1

    results: list[dict] = []
    max_stable = 0
    unverified_ok = False
    overall_started = time.perf_counter()

    for level in levels:
        endpoint_cfg = dict(base_endpoint)
        endpoint_cfg["context_size"] = level + 512
        proc = None
        print_msg(
            "\n"
            + _("Teste Kontextstufe ~{level} Tokens (Server -c {ctx})...").format(
                level=level, ctx=endpoint_cfg["context_size"]
            )
        )
        stage_started = time.perf_counter()
        try:
            # In einem Worker-Thread: Container-Backends (Ollama) warten in
            # start_server synchron auf ihre API und duerfen dabei nicht in
            # der laufenden Event-Loop haengen.
            proc, command = await _start_server(
                backend,
                name,
                model_path,
                profile,
                endpoint_cfg,
                cfg["benchmark"],
                out_dir / f"{name}-server_{level}.log",
            )
            await asyncio.to_thread(
                backend.wait_health,
                base_url,
                float(endpoint_cfg.get("startup_timeout_seconds", 300)),
                auth_headers(endpoint_cfg),
                proc,
            )
            # Ollama already waits for its API and prepares the model inside
            # start_server. Timing only wait_health loses that entire phase.
            cold_start = time.perf_counter() - stage_started
        except Exception as exc:
            result = {
                "context_target": level,
                "context_size": endpoint_cfg["context_size"],
                "status": CATEGORY_STARTUP_FAILED,
                "failure_category": CATEGORY_STARTUP_FAILED,
                "error": str(exc),
                "duration_seconds": time.perf_counter() - stage_started,
            }
            results.append(result)
            print_err(
                _("Serverstart/KV-Cache fehlgeschlagen bei ~{level} Tokens: {error}").format(
                    level=level, error=exc
                )
            )
            _cleanup_failed_start(backend, name, proc)
            break
        except BaseException:
            # Also clean up a handle when cancellation happens during the
            # subsequent health wait instead of during start_server.
            _cleanup_failed_start(backend, name, proc)
            raise

        try:
            try:
                probe = await backend.probe_context(base_url, level, endpoint_cfg)
            except Exception as exc:  # noqa: BLE001 - ein defekter Probe darf den Ergebnisbericht nicht verhindern
                probe = {
                    "ok": False,
                    "target_prompt_tokens": level,
                    "failure_category": CATEGORY_PROBE_ERROR,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            result = {
                "context_target": level,
                "context_size": endpoint_cfg["context_size"],
                "status": "ok" if probe["ok"] else "request_failed",
                "cold_start_seconds": cold_start,
                "server_command": command,
                "probe": probe,
                "duration_seconds": time.perf_counter() - stage_started,
            }
            if not probe["ok"]:
                result["failure_category"] = probe.get("failure_category")
            results.append(result)
            if probe["ok"]:
                measured = probe.get("actual_prompt_tokens")
                verified_count = measured if type(measured) is int and measured > 0 and not probe.get("actual_unverified") else None
                if verified_count is not None:
                    max_stable = max(max_stable, verified_count)
                elif name == "llama_cpp" and not probe.get("actual_unverified"):
                    # Legacy text path: llama.cpp's /tokenize may fail; keep the
                    # historical fallback to the target level there.
                    max_stable = max(max_stable, level)
                else:
                    # HTTP backends: only a measured token count counts as verified.
                    unverified_ok = True
                actual = verified_count if verified_count is not None else _("unbekannt")
                print_msg(
                    "[OK] "
                    + _("Ziel {level}, tatsaechlich tokenisiert: {actual}").format(
                        level=level, actual=actual
                    ),
                    style="green",
                )
            else:
                print_err(
                    _("Request fehlgeschlagen bei ~{level} Tokens: {error}").format(
                        level=level, error=probe.get("error")
                    )
                )
                break
        finally:
            if proc is not None:
                backend.stop_server(proc)
            await asyncio.sleep(1)

    result_doc = {
        "status": "ok" if max_stable else ("unverified" if unverified_ok else "failed"),
        "backend": name,
        "model": model["name"],
        "model_path": model_path,
        "profile": profile.get("name"),
        "max_stable_prompt_tokens": max_stable,
        "levels": results,
        "duration_seconds": time.perf_counter() - overall_started,
    }
    write_json(out_dir / "oom.json", result_doc)
    print_msg("\n" + _("Maximale stabile gemessene Promptlaenge: {tokens} Tokens").format(tokens=max_stable))
    print_msg(_("Ergebnis: {path}").format(path=out_dir / "oom.json"), style="green")
    return 0 if max_stable else 1
