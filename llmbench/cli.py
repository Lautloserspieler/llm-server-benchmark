from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .backend_setup import SUPPORTED_BACKENDS
from .bootstrap import bootstrap_config
from .compare import compare_summaries
from .config import apply_duration_preset, load_config, save_example, validate_config
from .doctor import doctor
from .i18n import _
from .progress import make_reporter
from .runner import run_suite


def _print_doctor(data: dict) -> int:
    failed = False
    print("\nWerkzeuge")
    print("---------")
    for x in data["checks"]:
        mark = "OK" if x["ok"] else "FEHLT"
        print(f"[{mark:5}] {x['name']}: {x.get('resolved') or x.get('configured')}")
        if x.get("error"):
            print(f"          {x['error']}")
        flags = x.get("flags") or {}
        if flags.get("missing_optional"):
            print(f"          Optionale Flags fehlen: {', '.join(flags['missing_optional'])}")
        devices = (x.get("build") or {}).get("devices_output") or ""
        for line in devices.splitlines():
            if "Device" in line or "load_backend" in line:
                print(f"          {line.strip()[:120]}")
        failed = failed or not x["ok"]

    print("\nModelle")
    print("-------")
    for x in data["models"]:
        mark = "OK" if x["exists"] else "FEHLT"
        print(f"[{mark:5}] {x['name']}: {x['path']}")
        if x.get("hint"):
            print(f"          {x['hint']}")
        failed = failed or not x["exists"] or (x.get("problem") or {}).get("level") == "error"

    hw = data["hardware"]
    print("\nHardware")
    print("--------")
    print(f"CPU: {hw.get('cpu', {}).get('name')}")
    print(f"RAM: {(hw.get('memory', {}).get('total_bytes') or 0) / (1024 ** 3):.1f} GiB")
    power_scheme = (hw.get("power_scheme") or "unbekannt").replace("\ufffd", "?")
    print(f"Energieplan: {power_scheme}")
    for gpu in hw.get("gpus", []):
        print(f"GPU: {gpu.get('vendor')} {gpu.get('name')} – {gpu.get('memory.total')} MiB VRAM")

    print(f"\nKonfigurations-Fingerabdruck: {data.get('config_fingerprint')}")
    print(
        _("(Basis: aktuelle Konfiguration. Er aendert sich mit Testdauer und Hardware-Auswahl; "
          "der Wert im Bericht gilt fuer den tatsaechlichen Lauf und muss auf allen verglichenen Servern identisch sein.)")
    )

    if data.get("warnings"):
        print("\nHinweise")
        print("--------")
        for warning in data["warnings"]:
            print(f" - {warning}")
    return 1 if failed else 0


def _auto_install_llama_cpp_windows(root: Path) -> bool:
    core_script = root / "scripts" / "START_BENCHMARK_CORE.ps1"
    if not core_script.is_file():
        print(f"Automatisches llama.cpp-Setup fehlt: {core_script}", file=sys.stderr)
        return False

    print("\nllama.cpp fehlt. Starte automatische Installation...")
    print("Der passende Windows-Build (CUDA bei NVIDIA, sonst CPU) wird von GitHub geladen.")
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(core_script),
                "-LlamaCppOnly",
            ],
            cwd=str(root),
            check=False,
        )
    except OSError as exc:
        print(f"PowerShell konnte nicht gestartet werden: {exc}", file=sys.stderr)
        return False

    if proc.returncode != 0:
        print(
            f"Automatische llama.cpp-Installation ist mit Exitcode {proc.returncode} fehlgeschlagen.",
            file=sys.stderr,
        )
        return False
    return True


def _auto_install_llama_cpp_unix(root: Path) -> bool:
    from llmbench.llama_cpp_setup import ensure_llama_cpp

    print("\nllama.cpp fehlt. Suche einen passenden vorgebauten Build auf GitHub...")
    try:
        state = ensure_llama_cpp(root, log=print)
    except Exception as exc:
        print(f"Automatische llama.cpp-Installation fehlgeschlagen: {exc}", file=sys.stderr)
        return False
    print(f"llama.cpp {state.get('tag')} ({state.get('backend')}) wurde installiert.")
    return True


def run_setup_wizard(allow_system_search: bool = False) -> int:
    from llmbench import backend_model_select, backend_select
    from llmbench.utils import print_err, print_msg, print_panel
    from rich.prompt import Prompt

    from llmbench.i18n import detect_language, language_preselected, save_language, set_language

    if language_preselected():
        lang_val = detect_language()
    else:
        lang_val = Prompt.ask(
            "[cyan]Which language do you want to use? / Welche Sprache möchtest du nutzen? (de/en)[/cyan]",
            choices=["de", "en"],
            default="de",
        )
        save_language(lang_val)
    set_language(lang_val)

    print_panel(
        _("Zuerst wird das Backend gewaehlt, danach nur dazu passende Modelle."),
        title=_("LLM Server Benchmark - Einrichtung"),
    )

    root = Path(".").resolve()
    config_path = root / "benchmark.yaml"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Minimalen Config-Rahmen anlegen. Die Backend-Auswahl ersetzt anschliessend
    # bewusst das Default-Backend und die Modellauswahl die Model-Liste.
    bootstrap_config(
        str(config_path),
        root,
        root / "tools" / "llama.cpp",
        models_dir,
        allow_system_search,
        language=lang_val,
    )

    print_msg(_("Backend auswaehlen und bei Bedarf installieren..."), style="blue")
    if backend_select.select_backends(root, config_path) != 0:
        print_err(_("Backend-Auswahl fehlgeschlagen."))
        return 1

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    backend = str((cfg.get("tools") or {}).get("backend") or "llama_cpp")

    # llama.cpp ist das einzige Backend mit lokalen Binary-Voraussetzungen.
    if backend == "llama_cpp":
        llama_dir = root / "tools" / "llama.cpp"
        ext = ".exe" if platform.system() == "Windows" else ""
        bench = llama_dir / f"llama-bench{ext}"
        server = llama_dir / f"llama-server{ext}"
        if not (bench.exists() and server.exists()):
            print_msg(_("llama.cpp fehlt und wird jetzt installiert."), style="blue")
            ok = (
                _auto_install_llama_cpp_windows(root)
                if platform.system() == "Windows"
                else _auto_install_llama_cpp_unix(root)
            )
            if not ok:
                print_err(_("Einrichtung abgebrochen, weil llama.cpp nicht installiert werden konnte."))
                return 1

    try:
        backend_model_select.select_models_for_backend(
            config_path,
            models_dir,
            force_select=True,
            prepare_selected=True,
        )
    except Exception as exc:
        print_err(_("Modellauswahl fehlgeschlagen: {error}").format(error=exc))
        return 1

    import socket

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    cfg.setdefault("project", {})["server_name"] = Prompt.ask(
        "[cyan]" + _("Name dieses Servers fuer den Vergleich") + "[/cyan]",
        default=socket.gethostname(),
    )
    cfg.setdefault("project", {})["language"] = lang_val
    from llmbench.utils import write_text_atomic

    write_text_atomic(
        config_path,
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=120),
        mode=0o600,
    )

    print_panel(
        _("Konfiguration gespeichert: {path}").format(path=config_path)
        + "\n"
        + _("Backend: {backend}").format(backend=backend)
        + "\n"
        + _("Nächster Schritt: {command}").format(
            command="llmbench doctor --config benchmark.yaml"
        ),
        title=_("Fertig"),
    )
    return 0


def _validate_config_path(config_path: str) -> bool:
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        print(f"Konfiguration konnte nicht geladen werden: {exc}", file=sys.stderr)
        return False
    errors = validate_config(cfg)
    if not errors:
        return True
    print("Konfigurationsfehler:", file=sys.stderr)
    for error in errors:
        print(f" - {error}", file=sys.stderr)
    return False


def _performance_mode(cfg: dict, disabled: bool = False) -> Any:
    """Volle Leistung fuer die Dauer eines Laufs (siehe llmbench/performance.py)."""
    from llmbench.performance import PerformanceMode, format_steps
    from llmbench.utils import print_msg

    perf_cfg = cfg.get("performance") or {}
    if disabled or not perf_cfg.get("enabled", True):
        return contextlib.nullcontext(None)

    class _Announcing(PerformanceMode):
        def apply(self) -> dict:
            print_msg(_("Volle Leistung wird eingestellt (Energieplan, Turbo, Power-Limits)..."), style="blue")
            report = super().apply()
            for line in format_steps(self.steps):
                print(f"  {line}")
            if self.failed_steps() or any(s["status"] == "skipped" for s in self.steps):
                print_msg(
                    _("Nicht alles liess sich setzen. Fuer volle Leistung als root bzw. Administrator starten."),
                    style="yellow",
                )
            cfg["_performance_mode"] = report
            return report

    return _Announcing(
        cfg.get("_config_dir") or ".",
        restore_on_exit=bool(perf_cfg.get("restore_after_run", False)),
        use_sudo=bool(perf_cfg.get("use_sudo", True)),
        log=lambda msg: print_msg(msg, style="yellow"),
    )


def _performance_command(args: argparse.Namespace) -> int:
    from llmbench.hardware import collect_hardware
    from llmbench.performance import STATE_FILE, restore_from_state

    cfg = load_config(args.config)
    root = Path(cfg.get("_config_dir") or ".")
    if args.action == "off":
        if restore_from_state(root, log=print):
            print(_("Vorherige Leistungseinstellungen wurden wiederhergestellt."))
        else:
            print(_("Es gibt keine von llmbench geaenderten Leistungseinstellungen."))
        return 0
    if args.action == "on":
        cfg.setdefault("performance", {}).update({"enabled": True, "restore_after_run": False})
        with _performance_mode(cfg) as perf:
            failed = perf.failed_steps()
        print(_("Volle Leistung bleibt aktiv. Zuruecksetzen: llmbench performance off"))
        return 1 if failed else 0
    state = root / STATE_FILE
    print(_("Von llmbench gesetzt: {state}").format(state=_("ja") if state.is_file() else _("nein")))
    print(f"{_('Energieplan')}: {collect_hardware().get('power_scheme') or _('unbekannt')}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmbench", description=_("Reproduzierbarer LLM-Server-Benchmark"))
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    setup = sub.add_parser("setup", help=_("Konfiguration interaktiv erstellen"))
    setup.add_argument(
        "--allow-system-search",
        action="store_true",
        help=_("Auch ausserhalb des Projekts nach llama.cpp und Modellen suchen (gefaehrdet die Vergleichbarkeit)"),
    )

    select_backend = sub.add_parser(
        "select-backend",
        help=_("Benchmark-Backend installieren/auswaehlen"),
    )
    select_backend.add_argument("--root", default=".")
    select_backend.add_argument("--config", default="benchmark.yaml")
    select_backend.add_argument(
        "--choose-only",
        action="store_true",
        help=_("Nur bereits installierte Backends anzeigen; nichts installieren."),
    )

    select_models = sub.add_parser(
        "select-models",
        help=_("Modelle passend zum aktuell konfigurierten Backend auswaehlen"),
    )
    select_models.add_argument("--config", default="benchmark.yaml")
    select_models.add_argument("--models-dir", default="models")
    select_models.add_argument(
        "--reuse",
        action="store_true",
        help=_("Gespeicherte llama.cpp-Auswahl wiederverwenden."),
    )
    select_models.add_argument(
        "--prepare",
        action="store_true",
        help=_("Ausgewaehlte Runtime-Modelle direkt herunterladen/vorbereiten."),
    )

    init = sub.add_parser("init", help=_("Beispielkonfiguration erzeugen"))
    init.add_argument("--output", default="benchmark.yaml")

    doc = sub.add_parser("doctor", help=_("Installation, Hardware und Modellpfade pruefen"))
    doc.add_argument("--config", default="benchmark.yaml")
    doc.add_argument("--json", action="store_true", dest="as_json")

    run = sub.add_parser("run", help=_("Benchmark-Suite ausfuehren"))
    run.add_argument("--config", default="benchmark.yaml")
    run.add_argument("--model", default=None, help=_("Nur ein benanntes Modell testen"))
    run.add_argument("--duration", choices=["short", "medium", "long"], default=None)
    run.add_argument(
        "--hardware",
        choices=["cpu", "gpu", "gpu_overload", "both"],
        default="both",
        help=(
            _("Hardware-Auswahl: cpu, gpu (mit VRAM-Preflight), gpu_overload "
            "(Full-GPU trotz VRAM-Warnung erzwingen) oder both.")
        ),
    )
    run.add_argument("--skip-endpoint", action="store_true")
    run.add_argument(
        "--collect-memory-bandwidth",
        action="store_true",
        help=_("Optionale Speicherbandbreiten-Telemetrie erfassen, wenn ein unterstuetzter Observer installiert ist."),
    )
    run.add_argument(
        "--plain",
        action="store_true",
        help=_("Nur einfache Textausgabe (keine Live-Statuszeile, keine farbige Ergebnisuebersicht)."),
    )
    run.add_argument(
        "--no-performance-mode",
        action="store_true",
        help=_("Energieplan und Power-Limits nicht anfassen (performance.enabled: false)."),
    )
    run.add_argument(
        "--stress",
        action="store_true",
        help=_("Nach dem normalen Lauf zusaetzlich TTFT-, Multi-Tenant-, OOM- und Quant-Stresstests starten."),
    )
    run.add_argument(
        "--ttft-concurrency", nargs="+", type=int, metavar="N",
        help=_("TTFT-Stufen fuer diesen Lauf, z. B. 1 2 4 (nur mit --stress)."),
    )
    run.add_argument(
        "--load-mode",
        choices=["closed_loop", "constant_rate", "poisson", "trace_replay"],
        default=None,
        help=_("Lastprofil fuer den Endpoint-Test: closed_loop, constant_rate, poisson oder trace_replay."),
    )
    run.add_argument(
        "--arrival-rates", nargs="+", type=float, metavar="RPS",
        help=_("Ankunftsraten in Requests/s fuer constant_rate oder poisson."),
    )
    run.add_argument(
        "--trace-path", default=None,
        help=_("Pfad zu einer JSONL-Trace-Datei fuer --load-mode trace_replay."),
    )
    run.add_argument(
        "--tokenizer-path", default=None,
        help=_("Lokale tokenizer.json oder 'server' fuer llama.cpp /tokenize zur Token-Kalibrierung."),
    )
    run.add_argument(
        "--slo-ttft-ms", type=float, default=None,
        help=_("SLO-Grenze fuer TTFT in Millisekunden."),
    )
    run.add_argument(
        "--slo-tpot-ms", type=float, default=None,
        help=_("SLO-Grenze fuer TPOT in Millisekunden."),
    )
    run.add_argument(
        "--slo-e2e-s", type=float, default=None,
        help=_("SLO-Grenze fuer die Gesamtlatenz (E2E) in Sekunden."),
    )
    run.add_argument(
        "--slo-success-rate", type=float, default=None,
        help=_("SLO-Mindesterfolgsrate zwischen 0 und 1."),
    )
    run.add_argument(
        "--seed", type=int, default=None,
        help=_("Zufalls-Seed fuer reproduzierbare Lastprofile und Endpoint-Anfragen."),
    )

    boot = sub.add_parser("bootstrap", help=_("Werkzeuge eintragen und GGUF-Modelle erkennen"))
    boot.add_argument("--config", default="benchmark.yaml")
    boot.add_argument("--root", default=".")
    boot.add_argument("--llama-dir", default="tools/llama.cpp")
    boot.add_argument("--models-dir", default="models")
    boot.add_argument("--allow-system-search", action="store_true")

    install_llama = sub.add_parser(
        "install-llama-cpp",
        help=_("llama.cpp unter Linux/macOS automatisch von GitHub laden (Vulkan bei GPU, sonst CPU)"),
    )
    install_llama.add_argument("--root", default=".")
    install_llama.add_argument("--llama-dir", default=None, help=_("Ziel, Standard: <root>/tools/llama.cpp"))
    install_llama.add_argument("--tag", default=None, help=_("Feste llama.cpp-Release-Kennung, z.B. b10604"))
    install_llama.add_argument(
        "--force", action="store_true", help=_("Auch neu installieren, wenn bereits ein lauffaehiger Build vorhanden ist")
    )
    install_llama.add_argument(
        "--backend",
        choices=["auto", "cuda", "vulkan", "cpu"],
        default=None,
        help=_("Build-Typ erzwingen. cuda baut aus Source (CUDA Toolkit/nvcc noetig) und faellt nie auf Vulkan zurueck"),
    )

    install_backend = sub.add_parser(
        "install-backend",
        help=_("Container-Backend automatisch installieren: Docker-Image laden"),
    )
    install_backend.add_argument("--backend", choices=list(SUPPORTED_BACKENDS), required=True)
    install_backend.add_argument("--image", default=None, help=_("Abweichendes Docker-Image statt des Standards"))
    install_backend.add_argument("--root", default=".", help=_("Projektwurzel fuer die Zustandsdatei"))

    uninstall_backend = sub.add_parser(
        "uninstall-backend",
        help=_("Container-Backend restlos entfernen: Container, Image, Zustandsdatei"),
    )
    uninstall_backend.add_argument("--backend", choices=list(SUPPORTED_BACKENDS), required=True)
    uninstall_backend.add_argument(
        "--purge-models",
        action="store_true",
        help=_("Zusaetzlich das Volume mit heruntergeladenen Modell-Gewichten entfernen"),
    )
    uninstall_backend.add_argument("--yes", action="store_true", help=_("Ohne Rueckfrage entfernen"))
    uninstall_backend.add_argument("--root", default=".", help=_("Projektwurzel fuer die Zustandsdatei"))

    comp = sub.add_parser("compare", help=_("Mehrere Serverlaeufe vergleichen"))
    comp.add_argument("inputs", nargs="+", help=_("Run-Ordner oder summary.json-Dateien"))
    comp.add_argument("--out", default="comparison")
    comp.add_argument("--strict", action="store_true")

    exp = sub.add_parser("export", help=_("Ergebnis-Paket als ZIP erzeugen"))
    exp.add_argument("run_dir", help=_("Pfad zum Ergebnisordner eines Laufs"))
    exp.add_argument("--output", default=None)

    community_settings = sub.add_parser("community-settings", help=_("Optionalen lokalen Community-Spitznamen verwalten"))
    community_settings.add_argument("--nickname")
    community_settings.add_argument("--clear-nickname", action="store_true")
    community_settings.add_argument("--show", action="store_true")
    community_settings.add_argument("--settings-file", default=None)

    community_export = sub.add_parser("community-export", help=_("Sanitierte lokale Community-JSON-Dateien erzeugen"))
    community_export.add_argument("inputs", nargs="+", help=_("Run-Ordner oder summary.json-Dateien"))
    community_export.add_argument("--out", default=None)
    community_export.add_argument("--preview", action="store_true")
    community_export.add_argument("--nickname")
    community_export.add_argument("--no-nickname", action="store_true")
    community_export.add_argument("--settings-file", default=None)
    community_export.add_argument("--exclude", default="")
    community_export.add_argument("--model-label", action="append", default=[])
    community_export.add_argument("--model-identity", action="append", default=[])
    community_export.add_argument("--non-interactive", action="store_true")
    community_export.add_argument("--rehash-models", action="store_true")

    community_validate = sub.add_parser("community-validate", help=_("Community-Export offline pruefen"))
    community_validate.add_argument("inputs", nargs="*")
    community_validate.add_argument("--schema", action="store_true")

    dl = sub.add_parser("download", help=_("Standard-Modelle ueber HuggingFace verwalten"))
    dl.add_argument(
        "--suite",
        choices=["small", "mid", "heavy", "extreme", "all"],
        default="small",
        help=(
            _("Modellklasse laden. 'all' umfasst small+mid+heavy; "
            "'extreme' ist bewusst separat und kann >100 GiB benoetigen.")
        ),
    )
    dl.add_argument("--models-dir", default="models")
    dl.add_argument(
        "--verify-only",
        action="store_true",
        help=_("Nichts herunterladen; nur pruefen, ob die Suite vollstaendig vorhanden ist."),
    )

    for name, help_text in (
        ("stress-ttft", _("TTFT-Latenz unter extremer Parallelitaet")),
        ("stress-multitenant", _("Zwei aktive Modellserver gleichzeitig")),
        ("stress-oom", _("Progressiver KV-Cache/Kontext-OOM-Test")),
        ("stress-quant", _("Gleiche Modelle mit verschiedenen Quantisierungen vergleichen")),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--config", default="benchmark.yaml")
        command.add_argument("--out", default=None)
        command.add_argument("--no-performance-mode", action="store_true")

    perf = sub.add_parser(
        "performance",
        help=_("Volle Leistung (Energieplan, Turbo, CPU/GPU-Power-Limits) ein-/ausschalten oder anzeigen"),
    )
    perf.add_argument("action", choices=["on", "off", "status"])
    perf.add_argument("--config", default="benchmark.yaml")

    return parser


def _run_all_stress(
    config_path: str, out_dir: Path, hardware_target: str = "both",
    ttft_concurrency: list[int] | None = None,
) -> dict[str, int]:
    from llmbench.stress.multitenant import run_multitenant
    from llmbench.stress.oom import run_oom_stress
    from llmbench.stress.quant import run_quant_stress
    from llmbench.stress.ttft import run_ttft_stress
    from llmbench.utils import ensure_dir, print_err, write_json

    stress_root = ensure_dir(out_dir / "stress")
    cfg = load_config(config_path)
    statuses: dict[str, int] = {}

    def _run(name: str, fn: Any) -> int:
        try:
            return fn()
        except Exception as exc:
            print_err(_("Stress-Test '{name}' fehlgeschlagen: {error}").format(name=name, error=exc))
            return 1

    statuses["ttft"] = _run("ttft", lambda: run_ttft_stress(
        config_path, stress_root / "ttft", hardware_target=hardware_target,
        concurrency=ttft_concurrency,
    ))
    statuses["oom"] = _run("oom", lambda: asyncio.run(run_oom_stress(config_path, stress_root / "oom", hardware_target=hardware_target)))
    if len(cfg.get("models", [])) >= 2:
        statuses["multitenant"] = _run(
            "multitenant",
            lambda: asyncio.run(run_multitenant(config_path, stress_root / "multitenant")),
        )
    else:
        statuses["multitenant"] = 2
    statuses["quant"] = _run("quant", lambda: asyncio.run(run_quant_stress(config_path, stress_root / "quant")))
    write_json(stress_root / "index.json", statuses)
    return statuses


def _uninstall_backend(args: argparse.Namespace) -> int:
    """Zeigt vor dem Loeschen, was entfernt wird, und fragt nach.

    Mehrere Gigabyte ohne Rueckfrage zu loeschen waere gegen die sonstige Praxis
    dieses Projekts. Ohne TTY (CI, Pipe) gibt es niemanden, der antworten
    koennte - dann wird nicht blockiert, sondern durchgefuehrt.
    """
    from llmbench.backend_setup import describe_backend_removal, remove_backend

    root = Path(args.root).resolve()
    plan = describe_backend_removal(args.backend, root, purge_models=args.purge_models)

    print(f"Folgendes wird fuer das Backend '{args.backend}' entfernt:")
    print(f" - Container: {plan['container']}")
    print(f" - Docker-Image: {plan['image']}")
    if plan["volume"]:
        print(f" - Docker-Volume (Modell-Gewichte): {plan['volume']}")
    else:
        print(f" - Volume '{plan['volume_kept']}' bleibt erhalten (--purge-models entfernt es ebenfalls)")
    print(f" - Zustandsdatei: {plan['state_file']}")
    if not plan["installed"]:
        print("Hinweis: Es ist keine Installation vermerkt. Es wird trotzdem aufgeraeumt.")

    if not args.yes and sys.stdin.isatty():
        answer = input("Wirklich entfernen? [j/N] ").strip().lower()
        if answer not in {"j", "ja", "y", "yes"}:
            print("Abgebrochen. Es wurde nichts entfernt.")
            return 1

    try:
        remove_backend(args.backend, root, purge_models=args.purge_models, log=print)
    except Exception as exc:
        print(f"Deinstallation des Backends '{args.backend}' fehlgeschlagen: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_stress_command(args: argparse.Namespace) -> int:
    output = args.out
    if args.cmd == "stress-ttft":
        from llmbench.stress.ttft import run_ttft_stress

        return run_ttft_stress(args.config, output)
    if args.cmd == "stress-multitenant":
        from llmbench.stress.multitenant import run_multitenant

        return asyncio.run(run_multitenant(args.config, output))
    if args.cmd == "stress-oom":
        from llmbench.stress.oom import run_oom_stress

        return asyncio.run(run_oom_stress(args.config, output))
    if args.cmd == "stress-quant":
        from llmbench.stress.quant import run_quant_stress

        return asyncio.run(run_quant_stress(args.config, output))
    return 2


def _apply_run_endpoint_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    """Uebernimmt optionale CLI-Last-, SLO- und Kalibrierungs-Flags in cfg['endpoint']."""
    ep = cfg.setdefault("endpoint", {})
    load_triggered = False
    if getattr(args, "load_mode", None) is not None:
        ep["load_mode"] = args.load_mode
        load_triggered = True
    if getattr(args, "arrival_rates", None) is not None:
        ep["arrival_rates_rps"] = [float(r) for r in args.arrival_rates]
        load_triggered = True
    if getattr(args, "trace_path", None) is not None:
        ep["trace_path"] = args.trace_path
        load_triggered = True
    if getattr(args, "tokenizer_path", None) is not None:
        ep["tokenizer_path"] = args.tokenizer_path
        cfg.setdefault("benchmark", {})["tokenizer_path"] = args.tokenizer_path
    if getattr(args, "seed", None) is not None:
        ep["seed"] = args.seed
        cfg.setdefault("benchmark", {})["seed"] = args.seed

    slo_updates: dict[str, float] = {}
    if getattr(args, "slo_ttft_ms", None) is not None:
        slo_updates["ttft_s_max"] = float(args.slo_ttft_ms) / 1000.0
    if getattr(args, "slo_tpot_ms", None) is not None:
        slo_updates["tpot_s_max"] = float(args.slo_tpot_ms) / 1000.0
    if getattr(args, "slo_e2e_s", None) is not None:
        slo_updates["e2e_s_max"] = float(args.slo_e2e_s)
    if getattr(args, "slo_success_rate", None) is not None:
        slo_updates["success_rate_min"] = float(args.slo_success_rate)
    if slo_updates:
        ep_slo = dict(ep.get("slo") or {})
        ep_slo.update(slo_updates)
        ep["slo"] = ep_slo
        load_triggered = True

    if load_triggered and not getattr(args, "skip_endpoint", False):
        ep["enabled"] = True


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "setup":
        return run_setup_wizard(args.allow_system_search)

    if args.cmd == "community-settings":
        from .community.settings import SettingsError, load, save
        path = Path(args.settings_file) if args.settings_file else None
        if sum(bool(item) for item in (args.nickname, args.clear_nickname, args.show)) != 1:
            print(_("Genau eine Community-Einstellungsaktion waehlen."), file=sys.stderr)
            return 2
        try:
            if args.show:
                nickname = load(path)
                print(json.dumps({"nickname": nickname}, ensure_ascii=False, sort_keys=True))
            else:
                save(None if args.clear_nickname else args.nickname, path)
            return 0
        except SettingsError:
            print(_("Community-Einstellungen sind ungueltig."), file=sys.stderr)
            return 2

    if args.cmd == "community-export":
        from .community.io import export_inputs
        from .community.settings import SettingsError, load
        from .community.identity import validate_label
        from .community.settings import validate_nickname
        if args.preview and args.out is not None:
            print(_("--preview kann nicht mit --out kombiniert werden."), file=sys.stderr)
            return 2
        if args.nickname and args.no_nickname:
            print(_("--nickname und --no-nickname koennen nicht kombiniert werden."), file=sys.stderr)
            return 2
        excluded = {part.strip() for part in args.exclude.split(",") if part.strip()}
        if excluded - {"hardware", "energy", "capabilities", "telemetry"}:
            print(_("Unbekannte Community-Export-Gruppe."), file=sys.stderr)
            return 2
        labels: dict[int, str] = {}
        identities: set[int] = set()
        try:
            for item in args.model_label:
                number, label = item.split("=", 1)
                index = int(number)
                if index < 1 or not label.strip():
                    raise ValueError
                if index in labels or index in identities:
                    raise ValueError
                labels[index] = validate_label(label)
            for item in args.model_identity:
                number, mode = item.split("=", 1)
                index = int(number)
                if index < 1 or mode != "fingerprint" or index in labels or index in identities:
                    raise ValueError
                identities.add(index)
            nickname = None if args.no_nickname else (args.nickname or load(Path(args.settings_file) if args.settings_file else None))
            if nickname is not None:
                nickname = validate_nickname(nickname)
        except (ValueError, SettingsError):
            print(_("Community-Export-Optionen sind ungueltig."), file=sys.stderr)
            return 2
        code, messages = export_inputs([Path(item) for item in args.inputs], out=None if args.preview else Path(args.out or "community-exports"), preview=args.preview, nickname=nickname, excluded=excluded, labels=labels, fingerprint_positions=identities, rehash_models=args.rehash_models, non_interactive=args.non_interactive)
        for message in messages:
            print(message, file=sys.stderr)
        return code

    if args.cmd == "community-validate":
        from .community.io import schema_text, validate_document
        if args.schema:
            if args.inputs:
                print(_("--schema akzeptiert keine Eingabedateien."), file=sys.stderr)
                return 2
            sys.stdout.buffer.write(schema_text())
            return 0
        if not args.inputs:
            print(_("Mindestens einen Community-Export angeben."), file=sys.stderr)
            return 2
        failed = 0
        for item in args.inputs:
            try:
                validate_document(Path(item))
                print(_("Gueltig: {path}").format(path=item))
            except ValueError as exc:
                failed += 1
                print(_("Ungueltig: {path}: {error}").format(path=item, error=exc), file=sys.stderr)
        return 1 if failed else 0

    if args.cmd == "download":
        from llmbench.download import download_models, verify_suite

        if args.verify_only:
            complete, missing = verify_suite(args.models_dir, args.suite)
            if complete:
                print(f"Suite '{args.suite}' ist vollstaendig vorhanden.")
                return 0
            print("Fehlende/unvollstaendige Modelle: " + ", ".join(missing), file=sys.stderr)
            return 1
        try:
            download_models(args.models_dir, args.suite)
            return 0
        except Exception as exc:
            print(f"Modell-Download fehlgeschlagen: {exc}", file=sys.stderr)
            return 1

    if args.cmd == "performance":
        return _performance_command(args)

    if args.cmd.startswith("stress-"):
        if not _validate_config_path(args.config):
            return 2
        with _performance_mode(load_config(args.config), args.no_performance_mode):
            return _run_stress_command(args)

    if args.cmd == "select-backend":
        from llmbench.backend_select import select_backends

        return select_backends(
            Path(args.root).resolve(),
            args.config,
            install_missing=not args.choose_only,
        )

    if args.cmd == "select-models":
        from llmbench.backend_model_select import select_models_for_backend

        try:
            select_models_for_backend(
                args.config,
                args.models_dir,
                force_select=not args.reuse,
                prepare_selected=args.prepare,
            )
            return 0
        except Exception as exc:
            print(
                _("Modellauswahl fehlgeschlagen: {error}").format(error=exc),
                file=sys.stderr,
            )
            return 1

    if args.cmd == "init":
        save_example(args.output)
        print(f"Beispielkonfiguration geschrieben: {Path(args.output).resolve()}")
        return 0

    if args.cmd == "bootstrap":
        result = bootstrap_config(
            args.config, args.root, args.llama_dir, args.models_dir, args.allow_system_search
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "install-llama-cpp":
        from llmbench.llama_cpp_setup import ensure_llama_cpp

        if args.backend:
            os.environ["LLMBENCH_LLAMACPP_BUILD_BACKEND"] = args.backend
        root = Path(args.root).resolve()
        llama_dir = Path(args.llama_dir) if args.llama_dir else None
        try:
            state = ensure_llama_cpp(root, llama_dir=llama_dir, tag=args.tag, force=args.force, log=print)
        except Exception as exc:
            print(f"llama.cpp-Installation fehlgeschlagen: {exc}", file=sys.stderr)
            return 1
        print(f"llama.cpp {state.get('tag')} ({state.get('backend')}) bereit.")
        return 0

    if args.cmd == "install-backend":
        from llmbench.backend_setup import ensure_backend

        try:
            state = ensure_backend(args.backend, Path(args.root).resolve(), args.image, log=print)
        except Exception as exc:
            print(f"Installation des Backends '{args.backend}' fehlgeschlagen: {exc}", file=sys.stderr)
            return 1
        print(f"Backend '{args.backend}' ist bereit: {state.get('image')}")
        if state.get("digest"):
            print(f"Image-Digest: {state['digest']}")
        return 0

    if args.cmd == "uninstall-backend":
        return _uninstall_backend(args)

    if args.cmd in {"doctor", "run"}:
        cfg = load_config(args.config)
        if args.cmd == "run":
            if args.duration:
                cfg = apply_duration_preset(cfg, args.duration)
            _apply_run_endpoint_overrides(cfg, args)

        errors = validate_config(cfg)
        if errors:
            print("Konfigurationsfehler:", file=sys.stderr)
            for error in errors:
                print(f" - {error}", file=sys.stderr)
            print("\nTipp: `llmbench setup` erstellt die Konfiguration interaktiv.")
            return 2

        if (args.cmd == "run" and args.ttft_concurrency is not None
                and (not args.stress or any(n < 1 for n in args.ttft_concurrency))):
            print("--ttft-concurrency benoetigt --stress und positive Werte.", file=sys.stderr)
            return 2

        if args.cmd == "doctor":
            data = doctor(cfg)
            if args.as_json:
                print(json.dumps(data, indent=2, ensure_ascii=False))
                return 0
            return _print_doctor(data)

        reporter = make_reporter(force_plain=args.plain)
        with _performance_mode(cfg, args.no_performance_mode):
            try:
                out = run_suite(
                    cfg,
                    selected_model=args.model,
                    skip_endpoint=args.skip_endpoint,
                    reporter=reporter,
                    hardware_target=args.hardware,
                    plain=args.plain,
                    collect_memory_bandwidth=args.collect_memory_bandwidth,
                )
            except KeyboardInterrupt:
                abort = getattr(reporter, "abort", None)
                if callable(abort):
                    abort()
                print(
                    "\n" + _("Benchmark durch Benutzer abgebrochen (Strg+C). Der Lauf ist unvollstaendig."),
                    file=sys.stderr,
                )
                return 130
            print(f"\nBenchmark abgeschlossen: {out}")
            pdf = out / "report.pdf"
            if pdf.exists():
                print(f"PDF-Bericht: {pdf}")
            print(f"HTML-Bericht: {out / 'report.html'}")
            print(f"CSV: {out / 'benchmarks.csv'}")
            print(f"JSON: {out / 'summary.json'}")
            if args.stress:
                statuses = _run_all_stress(args.config, out, args.hardware, args.ttft_concurrency)
                print(f"Stress-Ergebnisse: {out / 'stress' / 'index.json'} ({statuses})")
        return 0

    if args.cmd == "compare":
        report, issues = compare_summaries(args.inputs, args.out)
        print(f"Vergleich erstellt: {report}")
        compare_errors = [issue for issue in issues if issue["level"] == "error"]
        for issue in issues:
            marker = "FEHLER " if issue["level"] == "error" else "Hinweis"
            print(f"[{marker}] {issue['topic']}: {issue['message']}")
        if not issues:
            print("Vergleichbarkeit geprueft: Konfiguration, Build, Modelle und Profile stimmen ueberein.")
        if compare_errors and args.strict:
            return 1
        return 0

    if args.cmd == "export":
        from .export import export_run

        try:
            zip_path = export_run(args.run_dir, args.output)
            print(f"Ergebnis-Paket erzeugt: {zip_path}")
            return 0
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
