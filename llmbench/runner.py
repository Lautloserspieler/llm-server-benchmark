from __future__ import annotations

import asyncio
import csv
import traceback
from pathlib import Path
from typing import Any

from . import __version__
from .config import config_fingerprint, is_runtime_model_ref, public_config, resolve_path
from .context_capability import build_context_capability
from .endpoint import run_endpoint_load, run_sanity_check
from .energy import apply_energy_efficiency
from .hardware import collect_hardware
from .kv_cache import empty_kv_cache, normalize_kv_cache
from .llama_bench import build_ids_from_rows, flatten_bench_rows, probe_build
from .pdf_report import generate_run_pdf
from .progress import Reporter, make_reporter
from .report import generate_run_html
from .result_schema import encode_v3
from .soak import find_soak_profiles, run_soak_test
from .terminal_report import print_run_report
from .tuner import tune_gpu_layers_selection
from .backends import backend_name, get_backend, get_backend_capabilities
from .i18n import _
from .utils import console, ensure_dir, file_fingerprint, hostname, safe_name, utc_now_compact, utc_now_iso, write_json

BENCH_KINDS = ("prompt", "generation", "long_context")
SOAK_LABELS = (("short", "duration_short_seconds"), ("long", "duration_long_seconds"))
HARDWARE_TARGETS = ("cpu", "gpu", "gpu_overload", "both")


def _write_summary(path: Path, summary: dict[str, Any], cfg: dict[str, Any]) -> None:
    """Persist a copied v3 artifact while the active benchmark stays scalar."""
    write_json(path, encode_v3(summary, cfg.get("_gpu_layers_origins")))


def filter_profiles_by_hardware(profiles: list[dict[str, Any]], hardware_target: str) -> list[dict[str, Any]]:
    """Waehlt Profile nach `gpu_layers`: 0 gilt als CPU, alles andere als GPU.

    Es werden Kopien zurueckgegeben. Insbesondere darf `gpu_overload` nicht die
    geladene Benutzerkonfiguration dauerhaft mit `allow_oversized_gpu` veraendern.
    """
    if hardware_target == "cpu":
        return [dict(p) for p in profiles if int(p.get("gpu_layers", -1)) == 0]
    if hardware_target in ("gpu", "gpu_overload"):
        filtered = [dict(p) for p in profiles if int(p.get("gpu_layers", -1)) != 0]
        if hardware_target == "gpu_overload":
            for p in filtered:
                p["allow_oversized_gpu"] = True
        return filtered
    return [dict(p) for p in profiles]


def _soak_profiles_for(model: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    soak_cfg = cfg.get("soak") or {}
    if not soak_cfg.get("enabled", True):
        return None, None
    # The soak starts a CPU and a GPU server at the same time. Backends that
    # manage exactly one container cannot do that (capability multi_model).
    if not get_backend_capabilities(cfg).supports("multi_model"):
        return None, None
    return find_soak_profiles(model, soak_cfg)


def _soak_unsupported_message(model_name: str, backend: str) -> str:
    return (
        f"{model_name}: Soak-Test uebersprungen - das Backend '{backend}' verwaltet nur einen "
        "Container, der Soak braucht aber einen CPU- und einen GPU-Server gleichzeitig "
        "(Faehigkeit multi_model). Fuer den Dauerlast-Test llama.cpp als Backend verwenden."
    )


def count_tests(cfg: dict[str, Any], selected_model: str | None = None, hardware_target: str = "both") -> int:
    """Wie viele Einzeltests stehen an. Basis der Restzeitschaetzung."""
    total = 0
    for model in cfg.get("models", []):
        if selected_model and model["name"].lower() != selected_model.lower():
            continue
        profiles = filter_profiles_by_hardware(model.get("profiles") or [], hardware_target)
        total += len(profiles) * len(BENCH_KINDS)
        if hardware_target == "both":
            cpu_profile, gpu_profile = _soak_profiles_for(model, cfg)
            if cpu_profile and gpu_profile:
                total += len(SOAK_LABELS)
    return total


def planned_kinds(cfg: dict[str, Any], selected_model: str | None = None, hardware_target: str = "both") -> list[str]:
    """Testart jedes geplanten Einzeltests in Ausfuehrungsreihenfolge (Basis der Restzeit).

    Die Laenge entspricht immer ``count_tests``.
    """
    kinds: list[str] = []
    for model in cfg.get("models", []):
        if selected_model and model["name"].lower() != selected_model.lower():
            continue
        profiles = filter_profiles_by_hardware(model.get("profiles") or [], hardware_target)
        kinds.extend(list(BENCH_KINDS) * len(profiles))
        if hardware_target == "both":
            cpu_profile, gpu_profile = _soak_profiles_for(model, cfg)
            if cpu_profile and gpu_profile:
                kinds.extend(f"soak_{entry[0]}" for entry in SOAK_LABELS)
    return kinds


def _model_meta(model: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    raw_path = str(model["path"])
    runtime_ref = is_runtime_model_ref(raw_path, cfg, backend_name(cfg))
    if runtime_ref:
        fingerprint: dict[str, Any] = {
            "path": raw_path,
            "exists": True,
            "size_bytes": None,
        }
        path = raw_path
    else:
        path = resolve_path(raw_path, cfg)
        fingerprint = file_fingerprint(
            path,
            with_hash=bool(cfg["project"].get("hash_models", True)),
        )
    meta: dict[str, Any] = {
        "name": model["name"],
        "path": str(fingerprint.get("path") or path),
        "exists": bool(fingerprint.get("exists")),
        "size_bytes": fingerprint.get("size_bytes"),
        "quality_gate": model.get("quality_gate"),
        "notes": model.get("notes"),
    }
    # Shared model catalog: lets `compare` tell whether two backends measured the same
    # model and whether its quantization/precision matches.
    for key in ("catalog_id", "precision"):
        if model.get(key):
            meta[key] = model[key]
    if runtime_ref:
        meta["runtime_reference"] = True
    if fingerprint.get("sha256"):
        meta["sha256"] = fingerprint["sha256"]
    if fingerprint.get("shard_count"):
        meta["shard_count"] = fingerprint["shard_count"]
        meta["shards"] = fingerprint.get("shards") or []
    if fingerprint.get("error"):
        meta["fingerprint_error"] = fingerprint["error"]
    return meta


def _tool_info(cfg: dict[str, Any]) -> dict[str, Any]:
    """Identitaet der Messwerkzeuge festhalten: ohne sie ist ein Vergleich
    zwischen zwei Servern nicht belegbar."""
    with_hash = bool(cfg["project"].get("hash_tools", True))
    info: dict[str, Any] = {"llmbench_version": __version__}
    name = backend_name(cfg)

    if name in {"vllm", "ollama", "sglang"}:
        # Bei einem Container-Backend gibt es keine Programmdatei, die sich
        # hashen liesse. Image-Tag und -Digest uebernehmen exakt dieselbe Rolle:
        # sie belegen, welche Serverversion gemessen hat.
        from .backend_setup import default_image
        from .docker_backend import image_digest

        image = cfg["tools"].get(f"{name}_image") or default_image(name)
        digest = None
        try:
            digest = image_digest(image)
        except Exception:
            digest = None
        info[name] = {"image": image, "digest": digest}
        return info

    info["llama_bench"] = probe_build(cfg["tools"]["llama_bench"], with_hash=with_hash)
    server_exe = cfg["tools"].get("llama_server")
    if server_exe:
        info["llama_server"] = {"binary": file_fingerprint(server_exe, with_hash=with_hash)}
    return info


def _check_gpu_backend(cfg: dict[str, Any], tools: dict[str, Any], hardware_target: str) -> str | None:
    """Vulkan darf auf NVIDIA nicht unbemerkt statt CUDA laufen (nur llama.cpp).

    Fordert der Nutzer CUDA an und der Build nutzt es nicht, bricht der Lauf ab.
    Sonst wird nur gewarnt, wenn eine NVIDIA-GPU vorhanden ist und GPU-Profile laufen.
    """
    if backend_name(cfg) != "llama_cpp":
        return None
    from . import gpu_backend
    from .llama_cpp_setup import nvidia_gpu_present, requested_backend

    uses_gpu = hardware_target != "cpu" and any(
        int(profile.get("gpu_layers", -1)) != 0
        for model in cfg.get("models", [])
        for profile in (model.get("profiles") or [])
    )
    try:
        requested = requested_backend()
    except ValueError:
        requested = None
    verdict = gpu_backend.check(
        tools,
        nvidia_present=nvidia_gpu_present(),
        uses_gpu=uses_gpu,
        requested=requested if requested != "auto" else None,
    )
    if verdict is None:
        return None
    level, message = verdict
    if level == "error":
        raise RuntimeError(message)
    return message


def _resolve_endpoint_profile(
    profiles: list[dict[str, Any]], model_name: str, endpoint_cfg: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    wanted = endpoint_cfg.get("profile")
    if not wanted:
        return profiles[0], None
    match = next((p for p in profiles if p.get("name") == wanted), None)
    if match:
        return match, None
    return profiles[0], (
        f"Profil '{wanted}' aus endpoint.profile existiert bei Modell "
        f"'{model_name}' nicht (oder passt nicht zur Hardware-Auswahl). "
        f"Stattdessen wurde '{profiles[0].get('name')}' verwendet."
    )


def run_suite(
    cfg: dict[str, Any],
    selected_model: str | None = None,
    skip_endpoint: bool = False,
    reporter: Reporter | None = None,
    hardware_target: str = "both",
    plain: bool = False,
    collect_memory_bandwidth: bool = False,
) -> Path:
    """Run a suite and always stop an optional bandwidth sidecar."""
    holder: dict[str, Any] = {}
    try:
        return _run_suite(
            cfg, selected_model, skip_endpoint, reporter, hardware_target, plain,
            collect_memory_bandwidth, holder,
        )
    finally:
        observer = holder.get("observer")
        if observer is not None:
            observer.stop()


def _run_suite(
    cfg: dict[str, Any],
    selected_model: str | None = None,
    skip_endpoint: bool = False,
    reporter: Reporter | None = None,
    hardware_target: str = "both",
    plain: bool = False,
    collect_memory_bandwidth: bool = False,
    observer_holder: dict[str, Any] | None = None,
) -> Path:
    if hardware_target not in HARDWARE_TARGETS:
        raise ValueError(f"Ungueltige Hardware-Auswahl: {hardware_target!r}. Erlaubt: {HARDWARE_TARGETS}")
    reporter = reporter or make_reporter()
    server_name = cfg["project"].get("server_name") or hostname()
    output_root = Path(resolve_path(cfg["project"]["output_dir"], cfg))
    run_dir = ensure_dir(output_root / f"{safe_name(server_name)}_{utc_now_compact()}")

    hardware = collect_hardware(output_root)
    write_json(run_dir / "hardware.json", hardware)
    tools = _tool_info(cfg)
    gpu_backend_warning = _check_gpu_backend(cfg, tools, hardware_target)
    observer = None
    if collect_memory_bandwidth:
        from .memory_bandwidth_observer import MactopObserver

        observer = MactopObserver(run_dir, enabled=True, hardware=hardware)
        if observer_holder is not None:
            observer_holder["observer"] = observer
        observer.start()

    backend = get_backend(cfg)

    seen_run_warnings: set[str] = set()
    soak_note_done = False
    summary: dict[str, Any] = {
        "schema_version": 2,
        "llmbench_version": __version__,
        "project": cfg["project"].get("name"),
        "server_name": server_name,
        # Tokens/s aus llama.cpp und vLLM sind nicht direkt vergleichbar;
        # compare.py lehnt einen solchen Vergleich anhand dieses Feldes ab.
        "backend": backend_name(cfg),
        "hardware_target": hardware_target,
        "started_at": utc_now_iso(),
        "config_path": cfg.get("_config_path"),
        "config": public_config(cfg),
        "config_fingerprint": config_fingerprint(cfg["benchmark"]),
        "tools": tools,
        "hardware": hardware,
        "telemetry": {"memory_bandwidth": []},
        "performance_mode": cfg.get("_performance_mode"),
        "warnings": [],
        "models": [],
    }
    if gpu_backend_warning:
        summary["warnings"].append(gpu_backend_warning)
        reporter.note(gpu_backend_warning)

    if hardware_target == "gpu_overload":
        summary["warnings"].append(
            "GPU-Overload-Modus aktiv: VRAM-Preflights werden fuer Full-GPU-Profile "
            "bewusst uebergangen. Kapazitaetsbedingte Ladefehler werden als "
            "skipped_capacity statt als Benchmarkfehler gewertet."
        )

    for step in (cfg.get("_performance_mode") or {}).get("steps", []):
        if step["status"] in ("failed", "skipped"):
            summary["warnings"].append(
                f"Volle Leistung nicht gesetzt - {step['name']}: {step.get('detail') or step['status']}"
            )

    build_ids: set[str] = set()
    reporter.run_started(
        server_name,
        count_tests(cfg, selected_model, hardware_target),
        planned_kinds(cfg, selected_model, hardware_target),
    )

    for model in cfg["models"]:
        if selected_model and model["name"].lower() != selected_model.lower():
            continue
        meta = _model_meta(model, cfg)
        model_dir = ensure_dir(run_dir / safe_name(model["name"]))

        if cfg["benchmark"].get("auto_tune"):
            reporter.note(f"Auto-Tuning fuer {model['name']} ...")
            endpoint_cfg_tune = dict(cfg.get("endpoint", {}))
            endpoint_cfg_tune.update(model.get("endpoint", {}) or {})
            selection = tune_gpu_layers_selection(
                cfg["tools"]["llama_server"],
                meta["path"],
                endpoint_cfg_tune,
                cfg["benchmark"],
                model_dir,
            )
            best_layers = selection.layers
            reporter.note(f"Optimal layers gefunden: {best_layers}")
            origins = cfg.get("_gpu_layers_origins")
            if not isinstance(origins, dict):
                origins = {}
                cfg["_gpu_layers_origins"] = origins
            if model.get("profiles"):
                original_name = str(model["profiles"][0].get("name") or "")
                # Auto-tuning replaces the configured setting with an observed
                # runtime choice; it must not inherit an earlier user request.
                origins.pop((str(model.get("name") or ""), original_name), None)
                model["profiles"][0]["gpu_layers"] = best_layers
                model["profiles"][0]["name"] = f"Auto-Tuned ({best_layers})"
            else:
                model["profiles"] = [{"name": f"Auto-Tuned ({best_layers})", "gpu_layers": best_layers}]
            if selection.successful:
                profile_name = str(model["profiles"][0]["name"])
                origins[(str(model.get("name") or ""), profile_name)] = {
                    "source": "calculated",
                    "evidence": {
                        "method": "derived_calculation",
                        "provider": "llmbench",
                        "metadata": {
                            "selected_gpu_layers": best_layers,
                            "selected_tps": selection.selected_tps,
                            "successful_candidates": selection.successful_candidates,
                        },
                    },
                }

        model_result: dict[str, Any] = {"model": meta, "profiles": []}
        if not meta["exists"]:
            model_result["status"] = "failed"
            model_result["error"] = f"Modelldatei nicht gefunden: {meta['path']}"
            summary["models"].append(model_result)
            summary["warnings"].append(model_result["error"])
            reporter.note(model_result["error"])
            _write_summary(run_dir / "summary.partial.json", summary, cfg)
            continue

        profiles = filter_profiles_by_hardware(model.get("profiles") or [], hardware_target)
        if not profiles:
            msg = (
                f"{model['name']}: Kein Profil passt zur Hardware-Auswahl '{hardware_target}' - "
                "Modell wird uebersprungen."
            )
            summary["warnings"].append(msg)
            reporter.note(msg)
            summary["models"].append(model_result)
            _write_summary(run_dir / "summary.partial.json", summary, cfg)
            continue

        quality_gate_cfg = model.get("quality_gate") or {}
        if quality_gate_cfg.get("enabled", False) and not skip_endpoint:
            reporter.note(f"Fuehre Quality Gate / Sanity Checks fuer {model['name']} aus ...")
            endpoint_cfg = dict(cfg.get("endpoint", {}))
            endpoint_cfg.update(model.get("endpoint", {}) or {})
            endpoint_cfg = backend.prepare_endpoint_config(endpoint_cfg)
            qg_profile, _ = _resolve_endpoint_profile(profiles, model["name"], endpoint_cfg)
            proc = None
            try:
                proc, _ = backend.start_server(
                    meta["path"],
                    qg_profile,
                    endpoint_cfg,
                    cfg["benchmark"],
                    model_dir / "llama-server-qg.log",
                )
                backend.wait_health(
                    endpoint_cfg["base_url"], float(endpoint_cfg.get("startup_timeout_seconds", 300)), proc=proc
                )
                passed, msg = asyncio.run(run_sanity_check(endpoint_cfg["base_url"], endpoint_cfg, quality_gate_cfg))
                model_result["quality_gate"] = {"passed": passed, "message": msg}
                if not passed:
                    summary["warnings"].append(f"{model['name']}: Quality Gate fehlgeschlagen. Modell wird uebersprungen. Grund: {msg}")
                    reporter.note("Warnung: Quality Gate fehlgeschlagen. Modell wird uebersprungen.")
                    model_result["status"] = "skipped_quality_gate"
                    summary["models"].append(model_result)
                    _write_summary(run_dir / "summary.partial.json", summary, cfg)
                    if proc is not None:
                        backend.stop_server(proc)
                    continue
                else:
                    reporter.note("Quality Gate bestanden.")
            except Exception as exc:
                summary["warnings"].append(f"{model['name']}: Quality Gate Fehler: {exc}")
                reporter.note(f"Warnung: Quality Gate Fehler: {exc}")
            finally:
                if proc is not None:
                    backend.stop_server(proc)

        for profile in profiles:
            profile_dir = ensure_dir(model_dir / safe_name(profile["name"]))
            profile_result: dict[str, Any] = {
                "name": profile["name"],
                "settings": profile,
                "benchmarks": {},
            }
            # HTTP-Backends starten ihren Server hier einmal pro Profil statt
            # dreimal, einmal je Testart. Fuer llama.cpp ist der Hook ein no-op.
            begin_error: str | None = None
            kv_observations: list[Any] = []
            try:
                backend.begin_profile(meta["path"], profile, cfg["benchmark"], profile_dir)
            except Exception as exc:
                begin_error = str(exc)
                summary["warnings"].append(
                    f"{model['name']}/{profile['name']}: Backend konnte nicht gestartet werden: {exc}"
                )
                reporter.note(f"Backend-Start fehlgeschlagen: {exc}")

            if begin_error is None:
                try:
                    kv_observations.extend(backend.collect_kv_cache_observations(
                        meta["path"], profile, cfg["benchmark"], profile_dir, "startup",
                    ))
                except Exception:
                    # Introspection is diagnostic-only.  Do not leak exception text
                    # because it can contain local URLs, headers, or credentials.
                    summary["warnings"].append(
                        f"{model['name']}/{profile['name']}: KV-Cache-Introspektion beim Start nicht verfuegbar."
                    )

            try:
                for kind in BENCH_KINDS:
                    reporter.test_started(model["name"], profile["name"], kind)
                    result: dict[str, Any]
                    if begin_error:
                        result = {
                            "kind": kind,
                            "status": "failed",
                            "error": f"Backend konnte nicht gestartet werden: {begin_error}",
                        }
                    else:
                        try:
                            result = backend.run_benchmark(
                                meta["path"],
                                profile,
                                kind,
                                profile_dir,
                                cfg["benchmark"],
                                on_progress=reporter.progress,
                            )
                        except Exception as exc:
                            result = {
                                "kind": kind,
                                "status": "failed",
                                "error": str(exc),
                                "traceback": traceback.format_exc(),
                            }
                    apply_energy_efficiency(
                        result,
                        default_repetitions=max(
                            1, int(cfg["benchmark"].get("repetitions", 1))
                        ),
                    )
                    reporter.test_finished(
                        result.get("status", "failed"),
                        flatten_bench_rows(result),
                        result.get("error"),
                    )
                    if result.get("status") == "failed" and result.get("error_detail"):
                        reporter.note(f"Backend-Fehlerausgabe:\n{result['error_detail']}")
                    build_ids.update(build_ids_from_rows(result))
                    for warn in [*(result.get("warnings") or []),
                                 *(result.get("telemetry") or {}).get("warnings", [])]:
                        # Dieselbe Telemetrie-Warnung (z. B. dauerhaft laufende Hintergrundprozesse)
                        # nicht fuer jeden Teiltest wiederholen.
                        if warn in seen_run_warnings:
                            continue
                        seen_run_warnings.add(warn)
                        summary["warnings"].append(f"{model['name']}/{profile['name']}/{kind}: {warn}")
                        reporter.note(warn)
                    profile_result["benchmarks"][kind] = result
                    if kind == "long_context":
                        profile_result["context_capability"] = build_context_capability(result)
            finally:
                if begin_error is None:
                    try:
                        kv_observations.extend(backend.collect_kv_cache_observations(
                            meta["path"], profile, cfg["benchmark"], profile_dir, "benchmark",
                        ))
                    except Exception:
                        summary["warnings"].append(
                            f"{model['name']}/{profile['name']}: KV-Cache-Introspektion nach dem Benchmark nicht verfuegbar."
                        )
                try:
                    profile_result["kv_cache"] = normalize_kv_cache(
                        backend_name(cfg), kv_observations, start_failed=begin_error is not None,
                    )
                except Exception:
                    # The normalizer is defensive, but an artifact must still be
                    # persisted if a future extension violates its contract.
                    profile_result["kv_cache"] = empty_kv_cache(backend_name(cfg), start_failed=begin_error is not None)
                try:
                    backend.end_profile()
                except Exception as exc:
                    summary["warnings"].append(
                        f"{model['name']}/{profile['name']}: Backend konnte nicht sauber beendet werden: {exc}"
                    )
            model_result["profiles"].append(profile_result)

        soak_cfg = dict(cfg.get("soak", {}))
        if hardware_target != "both":
            if soak_cfg.get("enabled", True) and not soak_note_done:
                soak_note_done = True
                reporter.note(
                    "Soak-Test fuer alle Modelle uebersprungen - er braucht CPU und GPU gleichzeitig, "
                    f"die Auswahl war aber '{hardware_target}'."
                )
        elif soak_cfg.get("enabled", True) and not backend.supports("multi_model"):
            msg = _soak_unsupported_message(model["name"], backend_name(cfg))
            summary["warnings"].append(msg)
            reporter.note(msg)
        elif soak_cfg.get("enabled", True):
            cpu_profile, gpu_profile = find_soak_profiles(model, soak_cfg)
            if not (cpu_profile and gpu_profile):
                msg = (
                    f"{model['name']}: Soak-Test uebersprungen - es fehlt ein CPU-Profil "
                    "(gpu_layers: 0) oder ein GPU-Profil. `llmbench bootstrap` neu ausfuehren "
                    "oder soak.cpu_profile/soak.gpu_profile explizit setzen."
                )
                summary["warnings"].append(msg)
                reporter.note(msg)
            else:
                soak_dir = ensure_dir(model_dir / "soak")
                model_result["soak"] = []
                for label, duration_key in SOAK_LABELS:
                    duration_seconds = int(soak_cfg.get(duration_key, 300))
                    reporter.test_started(
                        model["name"], f"{cpu_profile['name']} + {gpu_profile['name']}", f"soak_{label}"
                    )

                    def _on_tick(remaining: float, sample: dict[str, Any] | None, _label: str = label) -> None:
                        reporter.progress(note=f"Dauerlast {_label} · noch {int(remaining)}s", sample=sample)

                    result = run_soak_test(
                        backend, meta["path"], cpu_profile, gpu_profile, soak_cfg, cfg["benchmark"],
                        soak_dir, duration_seconds, label, on_tick=_on_tick,
                    )
                    rows = []
                    if result.get("status") == "ok":
                        if result["cpu"].get("avg_tps") is not None:
                            rows.append({"test": "soak_cpu_tps", "avg_ts": result["cpu"]["avg_tps"], "stddev_ts": 0.0})
                        if result["gpu"].get("avg_tps") is not None:
                            rows.append({"test": "soak_gpu_tps", "avg_ts": result["gpu"]["avg_tps"], "stddev_ts": 0.0})
                    reporter.test_finished(result.get("status", "failed"), rows, result.get("error"))
                    if result.get("throttling_suspected"):
                        warn = f"{model['name']}/soak_{label}: moegliches Throttling erkannt (Tokens/s fallen ueber die Laufzeit deutlich)."
                        summary["warnings"].append(warn)
                        reporter.note(warn)
                    for warn in (result.get("telemetry") or {}).get("warnings", []):
                        summary["warnings"].append(f"{model['name']}/soak_{label}: {warn}")
                    model_result["soak"].append(result)

        endpoint_cfg = dict(cfg.get("endpoint", {}))
        endpoint_cfg.update(model.get("endpoint", {}) or {})
        endpoint_cfg.setdefault("_config_dir", cfg.get("_config_dir"))
        endpoint_cfg = backend.prepare_endpoint_config(endpoint_cfg)
        if endpoint_cfg.get("enabled") and not skip_endpoint and not profiles:
            summary["warnings"].append(
                f"{model['name']}: Endpoint-Test uebersprungen - kein Profil passt zur Hardware-Auswahl "
                f"'{hardware_target}'."
            )
        elif endpoint_cfg.get("enabled") and not skip_endpoint:
            profile, note = _resolve_endpoint_profile(profiles, model["name"], endpoint_cfg)
            if note:
                summary["warnings"].append(note)
            endpoint_dir = ensure_dir(model_dir / "endpoint")
            reporter.note(f"Endpoint-Test fuer {model['name']} laeuft ...")
            proc = None
            try:
                if endpoint_cfg.get("auto_start", True):
                    proc, command = backend.start_server(
                        meta["path"],
                        profile,
                        endpoint_cfg,
                        cfg["benchmark"],
                        endpoint_dir / "llama-server.log",
                    )
                    cold_start_s = backend.wait_health(
                        endpoint_cfg["base_url"],
                        float(endpoint_cfg.get("startup_timeout_seconds", 300)),
                        proc=proc,
                    )
                else:
                    command = None
                    cold_start_s = backend.wait_health(endpoint_cfg["base_url"], 10)

                ep = run_endpoint_load(
                    endpoint_cfg["base_url"],
                    endpoint_cfg,
                    float(cfg["benchmark"].get("resource_sample_interval", 0.5)),
                    endpoint_dir,
                    target_pid=proc.pid if proc else None,
                )
                ep["server_command"] = command
                ep["profile"] = profile.get("name")
                ep["cold_start_seconds"] = cold_start_s
                model_result["endpoint"] = ep
                for warn in (ep.get("telemetry") or {}).get("warnings", []):
                    summary["warnings"].append(f"{model['name']}/endpoint: {warn}")
            except Exception as exc:
                model_result["endpoint"] = {
                    "status": "failed",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
                summary["warnings"].append(f"{model['name']}: Endpoint-Test fehlgeschlagen: {exc}")
            finally:
                if proc is not None:
                    backend.stop_server(proc)

        summary["models"].append(model_result)
        _write_summary(run_dir / "summary.partial.json", summary, cfg)

    if observer is not None:
        observation = observer.stop()
        if observation is not None:
            summary["telemetry"]["memory_bandwidth"].append(observation)
    summary["tools"]["llama_cpp_build_ids"] = sorted(build_ids)
    if len(build_ids) > 1:
        summary["warnings"].append(
            "Innerhalb dieses Laufs wurden mehrere llama.cpp-Builds gemeldet: "
            + ", ".join(sorted(build_ids))
        )
    summary["finished_at"] = utc_now_iso()
    _write_summary(run_dir / "summary.json", summary, cfg)
    artifact_summary = encode_v3(summary, cfg.get("_gpu_layers_origins"))
    _write_csv(run_dir / "benchmarks.csv", artifact_summary)
    _write_endpoint_csv(run_dir / "endpoint_load.csv", artifact_summary)
    generate_run_html(artifact_summary, run_dir / "report.html")
    try:
        generate_run_pdf(artifact_summary, run_dir / "report.pdf")
    except Exception as exc:
        summary["warnings"].append(f"PDF-Bericht konnte nicht erzeugt werden: {exc}")
        _write_summary(run_dir / "summary.json", summary, cfg)
        reporter.note(f"PDF-Bericht uebersprungen: {exc}")
    reporter.run_finished()
    if plain or not console.is_terminal:
        print_summary_table(summary)
    else:
        print_run_report(summary, console)
    return run_dir


def print_summary_table(summary: dict[str, Any]) -> None:
    """Einfache Ergebnisuebersicht als Klartext: Fallback fuer --plain und
    fuer Umleitung in eine Datei/ein Log, wo Farben und Rahmen stoeren wuerden."""
    from .result_schema import scalar_summary

    summary = scalar_summary(summary)
    rows: list[tuple[str, str, str, str, str]] = []
    for m in summary.get("models", []):
        model_name = str(m.get("model", {}).get("name") or "?")
        if m.get("status") == "failed":
            rows.append((model_name, "—", "—", "Fehler", str(m.get("error") or "")))
            continue
        for profile in m.get("profiles", []):
            for kind, result in profile.get("benchmarks", {}).items():
                bench_rows = flatten_bench_rows(result)
                if not bench_rows:
                    labels = {
                        "timeout": _("Zeitueberschreitung"),
                        "skipped_capacity": _("Kapazitaetsgrenze"),
                        "partial": _("Teilweise"),
                    }
                    label = labels.get(result.get("status"), _("Fehler"))
                    rows.append((model_name, str(profile.get("name")), kind, label, ""))
                    continue
                for row in bench_rows:
                    test_name = str(row.get("test"))
                    if result.get("status") == "partial":
                        test_name += f" ({_('Teilweise')})"
                    rows.append((
                        model_name,
                        str(profile.get("name")),
                        test_name,
                        f"{float(row.get('avg_ts') or 0):.2f}",
                        f"±{float(row.get('stddev_ts') or 0):.2f}",
                    ))
    if not rows:
        return

    headers = ("Modell", "Profil", "Test", "Tokens/s", "Stdabw.")
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def line(values: tuple[str, ...], filler: str = " ") -> str:
        cells = []
        for i, value in enumerate(values):
            cells.append(value.rjust(widths[i]) if i >= 3 else value.ljust(widths[i]))
        return filler.join(cells).rstrip()

    print()
    print("Ergebnisse")
    print(line(headers))
    print("-" * (sum(widths) + len(widths) - 1))
    for table_row in rows:
        print(line(table_row))
    warnings = summary.get("warnings") or []
    if warnings:
        print()
        print(f"Hinweise ({len(warnings)}):")
        for warning in warnings[:10]:
            print(f" - {warning}")
        if len(warnings) > 10:
            print(f"   ... und {len(warnings) - 10} weitere, siehe summary.json")


def _write_csv(path: Path, summary: dict[str, Any]) -> None:
    from .result_schema import scalar_summary
    from .kv_cache import kv_cache_scalar_fields

    persisted = summary
    summary = scalar_summary(summary)
    fields = [
        "server_name", "model", "profile", "kind", "status", "test", "avg_ts", "stddev_ts",
        "n_prompt", "n_gen", "n_depth", "n_threads", "n_gpu_layers", "backend",
        "gpu_info", "cpu_info", "build_commit", "config_fingerprint", "configured_gpu_layers",
        "gpu_layers_source", "avg_ts_source",
    ]
    for name in (
        "effective_max_context", "kv_dtype", "k_dtype", "v_dtype", "memory_allocation",
        "token_capacity", "prefix_caching", "attention_backend", "memory_budget_fraction",
        "runtime_version", "residency",
    ):
        fields.extend((f"kv_cache_{name}", f"kv_cache_{name}_source"))
    static = {"server_name", "model", "profile", "kind", "status", "config_fingerprint"}
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for model_index, m in enumerate(summary.get("models", [])):
            model_name = m.get("model", {}).get("name")
            for profile_index, profile in enumerate(m.get("profiles", [])):
                raw_profile = ((persisted.get("models") or [])[model_index].get("profiles") or [])[profile_index]
                layers = (raw_profile.get("settings") or {}).get("gpu_layers")
                layers_value = layers.get("value") if isinstance(layers, dict) else layers
                layers_source = (layers.get("source") or layers.get("status")) if isinstance(layers, dict) else ("unknown" if layers is not None else "")
                kv_values = kv_cache_scalar_fields(raw_profile.get("kv_cache"))
                csv_kv_values = {
                    f"kv_cache_{name}": kv_values.get(name)
                    for name in kv_values if not name.endswith("_source")
                }
                csv_kv_values.update({
                    f"kv_cache_{name}": value
                    for name, value in kv_values.items() if name.endswith("_source")
                })
                for kind, result in profile.get("benchmarks", {}).items():
                    base = {
                        "server_name": summary.get("server_name"),
                        "model": model_name,
                        "profile": profile.get("name"),
                        "kind": kind,
                        "status": result.get("status"),
                        "config_fingerprint": summary.get("config_fingerprint"),
                    }
                    rows = flatten_bench_rows(result)
                    if not rows:
                        w.writerow({
                            **base, "test": result.get("error"), "configured_gpu_layers": layers_value,
                            "gpu_layers_source": layers_source or "", "avg_ts_source": "", **csv_kv_values,
                        })
                        continue
                    for row_index, row in enumerate(rows):
                        raw_rows = (((raw_profile.get("benchmarks") or {}).get(kind) or {}).get("rows") or [])
                        raw_row = raw_rows[row_index] if row_index < len(raw_rows) else {}
                        raw_avg = raw_row.get("avg_ts")
                        w.writerow({
                            **base,
                            **{k: row.get(k) for k in fields if k not in static | {"configured_gpu_layers", "gpu_layers_source", "avg_ts_source"}},
                            "configured_gpu_layers": layers_value,
                            "gpu_layers_source": layers_source or "",
                            "avg_ts_source": (raw_avg.get("source") or raw_avg.get("status") or "") if isinstance(raw_avg, dict) else ("unknown" if raw_avg is not None else ""),
                            **csv_kv_values,
                        })


def _write_endpoint_csv(path: Path, summary: dict[str, Any]) -> None:
    """Persist endpoint/SLO/Goodput levels as CSV when endpoint measurements exist."""
    from .result_schema import scalar_summary

    summary = scalar_summary(summary)
    rows: list[dict[str, Any]] = []
    for m in summary.get("models", []):
        model_name = (m.get("model") or {}).get("name")
        ep = m.get("endpoint") or {}
        if ep.get("status") != "ok":
            continue
        load_mode = ep.get("load_mode") or "closed_loop"
        ep_cal_states = (ep.get("token_calibration") or {}).get("states") or {}
        ep_cal_state = (
            "exact"
            if (ep.get("token_calibration") or {}).get("verified")
            else (next(iter(ep_cal_states), None) or "")
        )
        for lv in ep.get("levels") or []:
            rm = lv.get("request_metrics") or {}
            reqs = rm.get("requests") or {}
            lat = rm.get("latency") or {}
            ttft = lat.get("ttft_s") or {}
            tpot = lat.get("tpot_s") or {}
            e2e = lat.get("e2e_s") or {}
            gp = rm.get("goodput") or {}
            sched = lv.get("scheduling") or {}
            cal = lv.get("token_calibration") or {}
            cal_states = cal.get("states") or {}
            cal_state = "exact" if cal.get("verified") else (next(iter(cal_states), None) or ep_cal_state)

            def _to_ms(val: Any) -> float | None:
                return round(float(val) * 1000.0, 3) if val is not None else None

            rows.append({
                "server_name": summary.get("server_name"),
                "model": model_name,
                "load_mode": load_mode,
                "concurrency": lv.get("concurrency"),
                "rate_rps": lv.get("rate_rps"),
                "requests": lv.get("requests"),
                "successful": lv.get("successful"),
                "failed": lv.get("failed"),
                "missed_arrivals": lv.get("missed_arrivals", 0),
                "system_tps": lv.get("system_tps"),
                "avg_interactivity_tps": lv.get("avg_interactivity_tps"),
                "ttft_p50_ms": _to_ms(ttft.get("p50") if ttft.get("p50") is not None else lv.get("ttft_p50_seconds")),
                "ttft_p95_ms": _to_ms(ttft.get("p95") if ttft.get("p95") is not None else lv.get("ttft_p95_seconds")),
                "ttft_p99_ms": _to_ms(ttft.get("p99")),
                "tpot_p50_ms": _to_ms(tpot.get("p50")),
                "tpot_p95_ms": _to_ms(tpot.get("p95")),
                "tpot_p99_ms": _to_ms(tpot.get("p99")),
                "e2e_p50_s": e2e.get("p50"),
                "e2e_p95_s": e2e.get("p95"),
                "request_goodput_rps": gp.get("requests_per_s"),
                "token_goodput_tps": gp.get("output_tokens_per_s"),
                "slo_pass": reqs.get("slo_pass"),
                "slo_fail": reqs.get("slo_fail"),
                "slo_unverifiable": reqs.get("slo_unverifiable"),
                "warmup_excluded": reqs.get("warmup_excluded"),
                "generator_saturated": sched.get("generator_saturated"),
                "max_dispatch_lag_s": sched.get("max_dispatch_lag_s"),
                "calibration_state": cal_state,
            })
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
