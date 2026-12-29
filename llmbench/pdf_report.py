"""PDF-Bericht eines Benchmarklaufs.

Erzeugt aus summary.json ein druckbares Dokument: Serverdaten, Nachweis der
Testbedingungen, Ergebnistabellen und Telemetrie je Modell und Profil.

reportlab wird bewusst erst beim Aufruf importiert. Fehlt das Paket, bleibt
der Lauf gueltig - es entfaellt nur der PDF-Bericht.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

from .llama_bench import flatten_bench_rows
from .utils import human_bytes
from .i18n import _
from .provenance import condition_rows
from .result_schema import provenance_rows, scalar_summary
from .telemetry_reporting import system_power_rows

INK = "#16212b"
MUTED = "#5d6b78"
LINE = "#d3dde2"
SOFT = "#f2f5f7"
ACCENT = "#1769aa"
GOOD = "#177245"
BAD = "#a12622"
WARN = "#8a5a11"

MAX_BARS = 14

# Prompt Processing misst Input-Tokens/s, Text Generation Output-Tokens/s.
# Beide liegen um eine Groessenordnung auseinander und bekommen deshalb je
# ein eigenes Diagramm - auf einer gemeinsamen Skala waeren die
# Generierungsbalken nicht mehr ablesbar.
KIND_TITLES = {
    "prompt": "Prompt Processing – Input-Tokens/s",
    "generation": "Text Generation – Output-Tokens/s",
    "long_context": "Long Context – Tokens/s gesamt (Prompt + Ausgabe) bei belegtem Kontext",
}


def _require_reportlab():
    try:
        import reportlab  # noqa: F401
    except ImportError as exc:  # pragma: no cover - haengt von der Umgebung ab
        raise RuntimeError(
            "Fuer den PDF-Bericht wird reportlab benoetigt: pip install reportlab"
        ) from exc


def _fmt(value: Any, digits: int = 2) -> str:
    try:
        if value is None:
            return "—"
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _unit(value: Any, unit: str, digits: int = 0) -> str:
    """Zahl mit Einheit. Fehlt der Wert, entfaellt auch die Einheit -
    "— %" liest sich sonst wie eine gemessene Null."""
    text = _fmt(value, digits)
    return text if text == "—" else f"{text} {unit}"


def _bar_chart(entries: list[tuple[str, float]], width: float):
    """Horizontales Balkendiagramm mit einer Reihe.

    Eine Groesse, eine Farbe, Werte direkt am Balken - damit braucht das
    Diagramm keine Legende und bleibt auch im Schwarzweissdruck lesbar.
    """
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor

    entries = entries[:MAX_BARS]
    row_height = 15.0
    label_width = min(150.0, width * 0.34)
    value_width = 62.0
    plot_width = max(60.0, width - label_width - value_width)
    height = row_height * len(entries) + 14

    drawing = Drawing(width, height)
    largest = max((v for _, v in entries), default=0.0) or 1.0

    # Grundlinie und zwei dezente Hilfslinien als Groessenanker
    for fraction in (0.5, 1.0):
        x = label_width + plot_width * fraction
        drawing.add(Line(x, 6, x, height - 8, strokeColor=HexColor(LINE), strokeWidth=0.5))
    drawing.add(Line(label_width, 6, label_width, height - 8,
                     strokeColor=HexColor(LINE), strokeWidth=0.8))

    for index, (label, value) in enumerate(entries):
        y = height - 12 - (index + 1) * row_height + 4
        bar_width = max(1.0, plot_width * (float(value) / largest))
        drawing.add(String(label_width - 6, y + 2, label[:32], fontName="Helvetica",
                           fontSize=7.5, fillColor=HexColor(MUTED), textAnchor="end"))
        drawing.add(Rect(label_width, y, bar_width, 8.5, fillColor=HexColor(ACCENT),
                         strokeColor=None))
        drawing.add(String(label_width + bar_width + 5, y + 2, _fmt(value),
                           fontName="Helvetica-Bold", fontSize=7.5, fillColor=HexColor(INK)))
    return drawing


def _wrap_cells(rows: list[list[str]]) -> list[list[Any]]:
    """Zellen als Paragraph setzen, damit lange Feldnamen/Werte umbrechen statt zu ueberlappen.

    Die erste Zeile (Kopf) bleibt Text; Zellinhalte sind bereits escaped.
    """
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph

    style = ParagraphStyle("cell", fontName="Helvetica", fontSize=7.5, leading=9, textColor=HexColor(INK),
                           wordWrap="CJK")
    return [rows[0]] + [[Paragraph(str(cell), style) for cell in row] for row in rows[1:]]


def _table(data: list[list[str]], col_widths: list[float], numeric_from: int = 2):
    from reportlab.lib import colors
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Table, TableStyle

    table = Table(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), HexColor(INK)),
        ("TEXTCOLOR", (0, 1), (-1, -1), HexColor(INK)),
        ("BACKGROUND", (0, 0), (-1, 0), HexColor(SOFT)),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, HexColor(LINE)),
        ("GRID", (0, 0), (-1, -1), 0.25, HexColor(LINE)),
        ("ALIGN", (numeric_from, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#fafbfc")]),
    ]))
    return table


def _styles():
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=base["Title"], fontSize=19, leading=23,
                                textColor=HexColor(INK), alignment=0, spaceAfter=2),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=9, leading=12,
                              textColor=HexColor(MUTED), spaceAfter=12),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontSize=12, leading=15,
                             textColor=HexColor(INK), spaceBefore=14, spaceAfter=5,
                             keepWithNext=True),
        "h3": ParagraphStyle("h3", parent=base["Heading3"], fontSize=9.5, leading=12,
                             textColor=HexColor(ACCENT), spaceBefore=9, spaceAfter=3,
                             keepWithNext=True),
        "body": ParagraphStyle("b", parent=base["Normal"], fontSize=8.5, leading=11.5,
                               textColor=HexColor(INK)),
        "muted": ParagraphStyle("m", parent=base["Normal"], fontSize=8, leading=11,
                                textColor=HexColor(MUTED)),
        "mutedKeep": ParagraphStyle("mk", parent=base["Normal"], fontSize=8, leading=11,
                                    textColor=HexColor(MUTED), keepWithNext=True),
        "warn": ParagraphStyle("w", parent=base["Normal"], fontSize=8, leading=11,
                               textColor=HexColor(WARN)),
    }


def _page_furniture(canvas, doc, server_name: str) -> None:
    from reportlab.lib.colors import HexColor

    canvas.saveState()
    canvas.setStrokeColor(HexColor(LINE))
    canvas.setLineWidth(0.5)
    canvas.line(doc.leftMargin, doc.pagesize[1] - doc.topMargin + 12,
                doc.pagesize[0] - doc.rightMargin, doc.pagesize[1] - doc.topMargin + 12)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(HexColor(MUTED))
    canvas.drawString(doc.leftMargin, doc.pagesize[1] - doc.topMargin + 17,
                      f"{_('LLM Server Benchmark')} – {server_name}")
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, doc.bottomMargin - 14,
                           f"{_('Seite')} {doc.page}")
    canvas.restoreState()


def _hardware_rows(hardware: dict[str, Any]) -> list[list[str]]:
    cpu = hardware.get("cpu") or {}
    memory = hardware.get("memory") or {}
    rows = [
        [_("Betriebssystem"), str(hardware.get("os") or "—")],
        [_("CPU"), f"{cpu.get('name') or '—'} ({cpu.get('physical_cores') or '?'} {_('Kerne')} / "
                f"{cpu.get('logical_cores') or '?'} Threads)"],
        [_("Arbeitsspeicher"), human_bytes(memory.get("total_bytes"))],
        [_("Energieplan"), str(hardware.get("power_scheme") or _("unbekannt"))],
    ]
    for gpu in hardware.get("gpus") or []:
        vram = gpu.get("memory.total")
        detail = f"{gpu.get('vendor') or ''} {gpu.get('name') or '—'}".strip()
        if vram:
            detail += f", {vram} MiB VRAM"
        if gpu.get("driver_version"):
            detail += f", Treiber {gpu['driver_version']}"
        if gpu.get("telemetry") == "none":
            detail += " (keine Telemetrie)"
        rows.append([f"GPU {gpu.get('index', 0)}", detail])
    if not (hardware.get("gpus") or []):
        rows.append(["GPU", "keine erkannt"])
    for domain in hardware.get("memory_domains") or []:
        item = (domain.get("bandwidth") or {}).get("theoretical") or {}
        if isinstance(item, dict):
            value = item.get("value")
            detail = f"{value:.2f} GB/s" if isinstance(value, (int, float)) else str(item.get("reason") or item.get("status") or "unavailable")
        else:
            detail = f"{item:.2f} GB/s" if isinstance(item, (int, float)) else "unavailable"
        rows.append([f"Memory bandwidth ({domain.get('id')})", f"Theoretical/spec: {detail}"])
    return rows


def _memory_bandwidth_rows(telemetry: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for observation in telemetry.get("memory_bandwidth") or []:
        item = observation.get("observed_during_benchmark") or {}
        if isinstance(item, dict):
            value = item.get("value")
            detail = f"{value:.2f} GB/s" if isinstance(value, (int, float)) else str(item.get("reason") or "unavailable")
        else:
            detail = f"{item:.2f} GB/s" if isinstance(item, (int, float)) else "unavailable"
        rows.append([
            str(observation.get("domain_id") or "—"),
            f"Observed runtime traffic ({observation.get('scope') or 'unknown'}): {detail}",
        ])
    return rows


def _provenance_rows(summary: dict[str, Any]) -> list[list[str]]:
    return [[label, value] for label, value in condition_rows(summary)]


def _soak_block(soak_runs: list[dict[str, Any]], styles: dict[str, Any], width: float) -> list[Any]:
    """Dauerlast-Abschnitt (CPU + GPU gleichzeitig), analog zu report.py._soak_table."""
    from reportlab.platypus import Paragraph

    if not soak_runs:
        return []

    block: list[Any] = [Paragraph(_("Dauerlast-Test (CPU + GPU gleichzeitig)"), styles["h3"])]
    rows = [[_("Dauer"), _("Pfad"), _("Tokens/s"), _("Frueh"), _("Spaet"), _("Erfolgreich"), _("Throttling")]]
    max_temps: list[str] = []

    for run in soak_runs:
        label = str(run.get("label") or "—")
        if run.get("status") != "ok":
            if run.get("status") == "timeout":
                status_label = _("Zeitüberschreitung")
            elif run.get("status") == "skipped_capacity":
                status_label = _("Kapazitaetsgrenze")
            else:
                status_label = _("Fehler")
            rows.append([label, status_label, "—", "—", "—", "—", "—"])
            if run.get("error"):
                block.append(Paragraph(f"{label}: {run['error']}", styles["warn"]))
            continue
        for path_label, path_data in (("CPU", run.get("cpu") or {}), ("GPU", run.get("gpu") or {})):
            rows.append([
                label, path_label,
                _fmt(path_data.get("avg_tps")),
                _fmt(path_data.get("early_window_avg_tps")),
                _fmt(path_data.get("late_window_avg_tps")),
                f"{path_data.get('successful', 0)}/{path_data.get('requests', 0)}",
                _("Ja") if path_data.get("throttling_suspected") else _("Nein"),
            ])
        for gpu in (run.get("telemetry") or {}).get("gpus") or []:
            if gpu.get("max_temperature_c"):
                max_temps.append(
                    f"{label}: GPU {gpu.get('index', 0)} {_fmt(gpu.get('max_temperature_c'), 0)} °C"
                )

    if len(rows) > 1:
        block.append(_table(rows, [
            width * 0.16, width * 0.10, width * 0.14, width * 0.14,
            width * 0.14, width * 0.16, width * 0.16,
        ]))
    if max_temps:
        block.append(Paragraph(
            _("Maximaltemperatur waehrend der Dauerlast: ") + ", ".join(max_temps), styles["muted"]
        ))
    return block


def _context_capability_block(
    capability: dict[str, Any] | None,
    width: float,
    styles: dict[str, Any],
) -> list[Any]:
    if not capability:
        return []

    from reportlab.platypus import Paragraph, Spacer

    maximum = capability.get("maximum_verified_context")
    failed = capability.get("first_failed_context")
    summary = (
        f"<b>{_('Maximal verifizierter Kontext')}:</b> "
        f"{maximum if maximum is not None else '—'} {_('Tokens')}"
    )
    if failed is not None:
        summary += (
            f" &middot; <b>{_('Erste fehlgeschlagene Kontextstufe')}:</b> "
            f"{failed} {_('Tokens')}"
        )

    rows = [[
        _("Kontexttiefe"),
        _("Prefill Tokens/s"),
        _("Decode Tokens/s"),
        _("Kombiniert Tokens/s"),
        _("Ergebnis"),
    ]]
    labels = {
        "pass": _("OK"),
        "oom": _("Kapazitaetsgrenze"),
        "timeout": _("Zeitueberschreitung"),
        "failed": _("Fehler"),
        "partial": _("Teilweise"),
        "unknown": _("unbekannt"),
    }
    for row in capability.get("curve") or []:
        result = str(row.get("result") or "unknown")
        rows.append([
            str(row.get("populated_context") if row.get("populated_context") is not None else "—"),
            _fmt(row.get("prefill_tps")),
            _fmt(row.get("decode_tps")),
            _fmt(row.get("combined_tps")),
            labels.get(result, result),
        ])

    out: list[Any] = [
        Spacer(1, 6),
        Paragraph(_("Kontext-Kapazitaet"), styles["mutedKeep"]),
        Paragraph(summary, styles["muted"]),
    ]
    if len(rows) > 1:
        out.append(_table(rows, [
            width * 0.20,
            width * 0.20,
            width * 0.20,
            width * 0.20,
            width * 0.20,
        ], numeric_from=0))
    return out


def generate_run_pdf(summary: dict[str, Any], path: str | Path) -> Path:
    _require_reportlab()
    value_provenance = provenance_rows(summary)
    summary = scalar_summary(summary)

    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        BaseDocTemplate, Frame, KeepTogether, PageTemplate, Paragraph, Spacer,
    )

    path = Path(path)
    styles = _styles()
    server_name = str(summary.get("server_name") or "unbekannt")

    doc = BaseDocTemplate(
        str(path), pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=20 * mm, bottomMargin=18 * mm,
        title=f"LLM Server Benchmark - {server_name}",
        author="llm-server-benchmark",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(
        id="main", frames=[frame],
        onPage=lambda canvas, d: _page_furniture(canvas, d, server_name),
    )])

    width = doc.width
    story: list[Any] = []

    story.append(Paragraph(f"Benchmark-Bericht {server_name}", styles["title"]))
    project = str(summary.get("project") or "").strip()
    prefix = f"{project} &middot; " if project and project not in ("LLM Server Benchmark", "Firmenweiter LLM Server Benchmark") else ""
    story.append(Paragraph(
        f"{prefix}Start "
        f"{summary.get('started_at') or '—'} &middot; Ende {summary.get('finished_at') or '—'}",
        styles["sub"]))

    story.append(Paragraph("Server und Hardware", styles["h2"]))
    story.append(_table([["Merkmal", "Wert"]] + _hardware_rows(summary.get("hardware") or {}),
                        [width * 0.28, width * 0.72], numeric_from=99))

    bandwidth_rows = _memory_bandwidth_rows(summary.get("telemetry") or {})
    if bandwidth_rows:
        story.append(Paragraph("Memory bandwidth runtime telemetry (experimental)", styles["h2"]))
        story.append(Paragraph(
            "Observed system traffic is not process-exclusive or universal effective bandwidth.",
            styles["muted"],
        ))
        story.append(_table([["Domain", "Observation"]] + bandwidth_rows,
                            [width * 0.28, width * 0.72], numeric_from=99))

    story.append(Paragraph("Nachweis der Testbedingungen", styles["h2"]))
    story.append(Paragraph(
        "Diese Angaben müssen auf allen verglichenen Servern übereinstimmen. "
        "<font face='Helvetica-Bold'>llmbench compare</font> prüft das und meldet Abweichungen.",
        styles["muted"]))
    story.append(Spacer(1, 4))
    story.append(_table(_wrap_cells([["Merkmal", "Wert"]] + [[escape(c) for c in r] for r in _provenance_rows(summary)]),
                        [width * 0.28, width * 0.72], numeric_from=99))

    if value_provenance:
        story.append(Paragraph(_("Wert-Provenienz"), styles["h2"]))
        rows = [[_("Feld"), _("Wert"), _("Quelle"), _("Evidenz")]]
        for item in value_provenance:
            evidence = item.get("evidence") or {}
            detail = " · ".join(str(evidence[key]) for key in ("method", "reference", "provider") if evidence.get(key))
            origin = item.get("source") or item.get("status") or "unknown"
            origin_label = {
                "requested": _("angefordert"), "defaulted": _("voreingestellt"),
                "detected": _("erkannt"), "calculated": _("berechnet"),
                "measured": _("gemessen"), "verified": _("verifiziert"),
                "unknown": _("unbekannt"), "unavailable": _("nicht verfuegbar"),
            }.get(str(origin), str(origin))
            rows.append([
                escape(str(item.get("path") or "")),
                escape(f"{item.get('value')} {item.get('unit') or ''}".strip()),
                escape(origin_label),
                escape(detail or str(item.get("reason") or "")),
            ])
        story.append(_table(_wrap_cells(rows), [width * 0.38, width * 0.20, width * 0.16, width * 0.26], numeric_from=99))

    warnings = summary.get("warnings") or []
    if warnings:
        story.append(Paragraph(f"{_('Hinweise zu diesem Lauf')} ({len(warnings)})", styles["h2"]))
        for warning in warnings[:20]:
            story.append(Paragraph(f"&bull; {warning}", styles["warn"]))
        if len(warnings) > 20:
            story.append(Paragraph(f"… und {len(warnings) - 20} weitere in summary.json",
                                   styles["muted"]))

    for model in summary.get("models", []):
        meta = model.get("model") or {}
        story.append(Paragraph(str(meta.get("name") or "Modell"), styles["h2"]))

        if model.get("status") == "failed":
            story.append(Paragraph(str(model.get("error") or "Fehlgeschlagen"), styles["warn"]))
            continue

        sha = meta.get("sha256") or "nicht berechnet"
        story.append(Paragraph(
            f"Datei: {meta.get('path') or '—'}<br/>Größe: {human_bytes(meta.get('size_bytes'))}"
            f" &middot; SHA256: {sha[:40]}{'...' if len(sha) > 40 else ''}"
            f" &middot; Quality Gate: {meta.get('quality_gate') or 'nicht bewertet'}",
            styles["muted"]))

        for profile in model.get("profiles", []):
            settings = profile.get("settings") or {}
            block: list[Any] = [Paragraph(
                f"{_('Profil')} {profile.get('name')} &middot; GPU-Layer {settings.get('gpu_layers')} "
                f"&middot; Threads {settings.get('threads', 'auto')}", styles["h3"])]

            rows = [[_("Bereich"), _("Test"), _("Tokens/s"), _("Stdabw."), _("Prompt"), _("Gen."), _("Tiefe")]]
            charts: dict[str, list[tuple[str, float]]] = {}
            for kind, result in (profile.get("benchmarks") or {}).items():
                bench_rows = flatten_bench_rows(result)
                if not bench_rows:
                    label = (_("Zeitüberschreitung") if result.get("status") == "timeout"
                             else _("Fehler"))
                    rows.append([kind, label, "—", "—", "—", "—", "—"])
                    continue
                for row in bench_rows:
                    rows.append([
                        kind, str(row.get("test")), _fmt(row.get("avg_ts")),
                        _fmt(row.get("stddev_ts")), str(row.get("n_prompt") or 0),
                        str(row.get("n_gen") or 0), str(row.get("n_depth") or 0),
                    ])
                    if row.get("avg_ts"):
                        charts.setdefault(kind, []).append(
                            (str(row.get("test")), float(row["avg_ts"]))
                        )

            block.append(_table(rows, [
                width * 0.14, width * 0.22, width * 0.14, width * 0.12,
                width * 0.12, width * 0.11, width * 0.13,
            ]))

            for kind, result in (profile.get("benchmarks") or {}).items():
                if result.get("status") == "partial" and result.get("error"):
                    block.append(Paragraph(
                        f"{kind}: {result['error']}",
                        styles["warn"],
                    ))

            block.extend(_context_capability_block(
                profile.get("context_capability"),
                width,
                styles,
            ))

            kv_cache = profile.get("kv_cache") or {}
            if kv_cache:
                kv_rows = [[_("Effektive KV-Cache-Konfiguration"), _("Wert")]]
                for key, label, unit in (
                    ("effective_max_context", _("Effektiver maximaler Kontext"), "tokens"),
                    ("kv_dtype", _("KV-Datentyp"), ""), ("k_dtype", _("K-Datentyp"), ""), ("v_dtype", _("V-Datentyp"), ""),
                    ("memory_allocation", _("KV-Zuweisung"), "bytes"), ("token_capacity", _("KV-Token-Kapazitaet"), "tokens"),
                    ("prefix_caching", _("Prefix-Caching"), ""), ("attention_backend", _("Attention-Backend"), ""),
                    ("memory_budget_fraction", _("Speicherbudget"), "fraction"), ("runtime_version", _("Runtime-Version"), ""),
                    ("residency", _("KV-Residenz"), ""),
                ):
                    value = kv_cache.get(key)
                    if value is None:
                        continue
                    if key == "memory_allocation" and value is not None:
                        value = human_bytes(value)
                    elif key == "memory_budget_fraction" and value is not None:
                        value = f"{float(value):.2%}"
                    elif unit:
                        value = f"{value} {unit}"
                    kv_rows.append([label, str(value)])
                if len(kv_rows) > 1:
                    block.append(_table(kv_rows, [width * 0.45, width * 0.55], numeric_from=99))

            for kind, entries in charts.items():
                block.append(KeepTogether([
                    Spacer(1, 5),
                    Paragraph(KIND_TITLES.get(kind, kind), styles["muted"]),
                    _bar_chart(entries, width),
                ]))

            telemetry_rows = [[_("Bereich"), _("GPU"), _("CPU Ø"), _("RAM Max"),
                               _("GPU Ø"), _("VRAM Max"), _("GPU Power Ø"), _("Temp Max")]]
            for kind, result in (profile.get("benchmarks") or {}).items():
                telemetry = result.get("telemetry") or {}
                for gpu in telemetry.get("gpus") or [{}]:
                    telemetry_rows.append([
                        kind, str(gpu.get("index", 0)),
                        _unit(telemetry.get("avg_cpu_percent"), "%"),
                        human_bytes(telemetry.get("max_ram_used_bytes")),
                        _unit(gpu.get("avg_util_gpu_percent"), "%"),
                        human_bytes(gpu.get("max_memory_used_bytes")),
                        _unit(gpu.get("avg_power_w"), "W"),
                        _unit(gpu.get("max_temperature_c"), "°C"),
                    ])
            if len(telemetry_rows) > 1:
                block.append(Spacer(1, 6))
                block.append(Paragraph(_("Hardware-Telemetrie"), styles["mutedKeep"]))
                block.append(_table(telemetry_rows, [
                    width * 0.13, width * 0.07, width * 0.14, width * 0.13,
                    width * 0.14, width * 0.13, width * 0.13, width * 0.13,
                ]))
            power_rows = system_power_rows(profile)
            if power_rows:
                block.append(Spacer(1, 6))
                block.append(Paragraph(_("System Power & Thermals"), styles["mutedKeep"]))
                power_table = [[_("Bereich"), _("Komponente"), _("Messwert"), _("Wert")]]
                power_table.extend([list(row) for row in power_rows])
                block.append(_table(
                    power_table,
                    [width * 0.16, width * 0.20, width * 0.32, width * 0.32],
                    numeric_from=99,
                ))
            story.extend(block)

        endpoint = model.get("endpoint")
        if endpoint and endpoint.get("status") == "ok":
            story.append(Paragraph(_("Endpoint-/Multi-User-Test"), styles["h3"]))
            rm = endpoint.get("request_metrics") or {}
            sched = endpoint.get("scheduling") or {}
            cal = endpoint.get("token_calibration") or {}
            if rm or sched or cal.get("records"):
                reqs = rm.get("requests") or {}
                gp = rm.get("goodput") or {}
                mode = endpoint.get("load_mode") or "closed_loop"
                summary_line = (
                    f"{_('Lastprofil')}: {mode} | "
                    f"{_('Token-Goodput')}: {_fmt(gp.get('output_tokens_per_s'))} tok/s | "
                    f"{_('SLO')}: {reqs.get('slo_pass', 0)}/{reqs.get('measured', 0)}"
                )
                if cal.get("records"):
                    cal_state = _("verifiziert") if cal.get("verified") else _("nicht verifiziert")
                    summary_line += f" | {_('Token-Kalibrierung')}: {cal_state}"
                story.append(Paragraph(summary_line, styles["mutedKeep"]))
                if sched.get("generator_saturated"):
                    story.append(Paragraph(
                        _("Warnung: Lastgenerator gesaettigt"), styles["warn"]
                    ))
            ep_rows = [[_("Concurrency"), _("Erfolgreich"), _("System TPS"), _("TPS/Request"),
                        _("TTFT P50 ms"), _("TTFT P95 ms")]]
            for level in endpoint.get("levels", []):
                lv_ttft = ((level.get("request_metrics") or {}).get("latency") or {}).get("ttft_s") or {}
                p50 = lv_ttft.get("p50") if lv_ttft.get("p50") is not None else level.get("ttft_p50_seconds")
                p95 = lv_ttft.get("p95") if lv_ttft.get("p95") is not None else level.get("ttft_p95_seconds")
                load_col = (
                    f"{_fmt(level.get('rate_rps'), 1)} RPS"
                    if level.get("rate_rps") is not None
                    else str(level.get("concurrency"))
                )
                ep_rows.append([
                    load_col,
                    f"{level.get('successful')}/{level.get('requests')}",
                    _fmt(level.get("system_tps")), _fmt(level.get("avg_interactivity_tps")),
                    _fmt(p50 * 1000) if p50 is not None else "—",
                    _fmt(p95 * 1000) if p95 is not None else "—",
                ])
            story.append(_table(ep_rows, [
                width * 0.13, width * 0.17, width * 0.18, width * 0.18,
                width * 0.17, width * 0.17,
            ], numeric_from=1))
        elif endpoint:
            story.append(Paragraph(
                f"Endpoint-Test fehlgeschlagen: {endpoint.get('error')}", styles["warn"]))

        story.extend(_soak_block(model.get("soak") or [], styles, width))

    story.append(Spacer(1, 12))
    story.append(Paragraph(
        _("Erzeugt mit llm-server-benchmark."), styles["muted"]))

    doc.build(story)
    return path


def generate_compare_pdf(
    summaries: list[dict[str, Any]],
    scores: dict[str, dict[str, Any]],
    issues: list[dict[str, str]],
    path: str | Path,
    soak_records: list[dict[str, Any]] | None = None,
    efficiency_records: list[dict[str, Any]] | None = None,
) -> Path:
    """Erzeugt einen PDF-Vergleichsbericht aus mehreren Server-Laeufen."""
    _require_reportlab()
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    path = Path(path)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("heading", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor(INK)))
    styles.add(ParagraphStyle("sub", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor(INK)))
    styles.add(ParagraphStyle("muted_p", parent=styles["Normal"], textColor=colors.HexColor(MUTED), fontSize=8))

    story = []
    story.append(Paragraph("LLM Server Vergleich", styles["heading"]))
    story.append(Spacer(1, 6))

    servers = [str(s.get("server_name") or "unbekannt") for s in summaries]
    story.append(Paragraph(f"Server: {', '.join(servers)}", styles["Normal"]))
    story.append(Spacer(1, 8))

    # Konsistenzprüfung
    if issues:
        errors = [i for i in issues if i["level"] == "error"]
        if errors:
            story.append(Paragraph(f"{len(errors)} Abweichung(en), die den Vergleich ungueltig machen:", styles["sub"]))
        else:
            story.append(Paragraph("Hinweise zur Vergleichbarkeit:", styles["sub"]))
        for issue in issues:
            marker = "FEHLER" if issue["level"] == "error" else "Hinweis"
            story.append(Paragraph(f"[{marker}] {issue['topic']}: {issue['message']}", styles["Normal"]))
        story.append(Spacer(1, 8))
    else:
        story.append(Paragraph(
            "Vergleichbarkeit geprueft: Konfiguration, Build, Modelle und Profile stimmen ueberein.",
            styles["Normal"],
        ))
        story.append(Spacer(1, 8))

    # Gesamtscore-Tabelle
    if scores and any(s.get("total") is not None for s in scores.values()):
        story.append(Paragraph("Gesamtscore", styles["sub"]))
        metric_labels = {"tg": "Text Generation", "pp": "Prompt Processing",
                         "ep_tps": "Endpoint TPS", "eff": "Effizienz (Tokens/J)"}
        score_header = ["Metrik"] + servers
        score_data = [score_header]
        for metric, label in metric_labels.items():
            row = [label]
            for srv in servers:
                val = scores.get(srv, {}).get("normalized", {}).get(metric)
                row.append(_fmt(val, 1) if val is not None else "—")
            score_data.append(row)
        total_row = ["Gesamtscore"]
        for srv in servers:
            val = scores.get(srv, {}).get("total")
            total_row.append(_fmt(val, 1) if val is not None else "—")
        score_data.append(total_row)

        tbl = Table(score_data, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK)),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("LINEABOVE", (0, -1), (-1, -1), 1.5, colors.HexColor(INK)),
        ]))
        story.append(tbl)
        story.append(Paragraph(
            "Score: bester Server je Metrik = 100. "
            "Gewichte: TG 35%, PP 25%, Endpoint 25%, Effizienz 15%.",
            styles["muted_p"],
        ))
        story.append(Spacer(1, 12))

    # Hardware-Tabelle
    story.append(Paragraph("Hardware", styles["sub"]))
    hw_header = ["Server", "CPU", "GPU", "RAM"]
    hw_data = [hw_header]
    for s in summaries:
        hw = s.get("hardware", {})
        gpus = hw.get("gpus") or []
        gpu_text = ", ".join(g.get("name", "?") for g in gpus) or "keine"
        ram = f"{(hw.get('memory', {}).get('total_bytes') or 0) / (1024 ** 3):.1f} GiB"
        hw_data.append([str(s.get("server_name") or "?"), hw.get("cpu", {}).get("name", "?"), gpu_text, ram])
    tbl = Table(hw_data, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 12))

    if efficiency_records:
        measured = [
            record for record in efficiency_records
            if record.get("tokens_per_joule") is not None
        ]
        if measured:
            story.append(Paragraph("Energieeffizienz", styles["sub"]))
            efficiency_data = [[
                "Server", "Modell", "Profil", "Bereich",
                "Tokens/J", "Wh/1k", "Energie", "Messumfang",
            ]]
            for record in measured:
                coverage = ", ".join(record.get("power_coverage") or []) or "—"
                scope = str(record.get("power_scope") or "unbekannt")
                efficiency_data.append([
                    str(record.get("server") or "—"),
                    str(record.get("model") or "—"),
                    str(record.get("profile") or "—"),
                    str(record.get("kind") or "—"),
                    _fmt(record.get("tokens_per_joule"), 4),
                    _fmt(record.get("wh_per_1k_tokens"), 4),
                    (
                        f"{_fmt(record.get('component_energy_wh'), 3)} Wh"
                        if record.get("component_energy_wh") is not None
                        else "—"
                    ),
                    f"{scope}: {coverage}",
                ])
            tbl = Table(efficiency_data, repeatRows=1)
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
                ("ALIGN", (4, 1), (6, -1), "RIGHT"),
            ]))
            story.append(tbl)
            story.append(Paragraph(
                "Das Effizienz-Ranking verwendet nur persistierte Tokens/Joule-Werte "
                "mit identischem Messumfang. Abweichende Scopes werden oben als Hinweis markiert.",
                styles["muted_p"],
            ))
            story.append(Spacer(1, 12))

    # Dauerlast-Vergleich (Soak): eine Zeile je Modell/Dauer/Pfad, ein Wert je Server.
    if soak_records:
        story.append(Paragraph("Dauerlast-Test (Soak)", styles["sub"]))
        keys = sorted({(r["model"], r["label"], r["path"]) for r in soak_records})
        lookup = {(r["server"], r["model"], r["label"], r["path"]): r for r in soak_records}
        soak_data = [["Modell", "Dauer", "Pfad"] + servers]
        for model_name, label, path_label in keys:
            row = [str(model_name or "—"), str(label or "—"), path_label]
            for srv in servers:
                rec = lookup.get((srv, model_name, label, path_label))
                if not rec:
                    row.append("—")
                    continue
                throttle = " (Throttling)" if rec.get("throttling") else ""
                row.append(f"{_fmt(rec.get('avg_tps'))}{throttle}")
            soak_data.append(row)
        tbl = Table(soak_data, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(SOFT)),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(LINE)),
            ("ALIGN", (3, 1), (-1, -1), "RIGHT"),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Details, Diagramme und Einzelwerte stehen im HTML-Bericht (comparison.html).",
        styles["muted_p"],
    ))

    doc.build(story)
    return path
