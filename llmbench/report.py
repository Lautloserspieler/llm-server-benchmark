from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from .llama_bench import flatten_bench_rows
from .utils import human_bytes
from .i18n import _
from .provenance import condition_rows
from .result_schema import provenance_rows, scalar_summary
from .telemetry_reporting import system_power_rows


def _kv_cache_block(kv_cache: dict[str, Any] | None) -> str:
    if not kv_cache:
        return ""
    labels = {
        "effective_max_context": _("Effektiver maximaler Kontext"), "kv_dtype": _("KV-Datentyp"),
        "k_dtype": _("K-Datentyp"), "v_dtype": _("V-Datentyp"), "memory_allocation": _("KV-Zuweisung"),
        "token_capacity": _("KV-Token-Kapazitaet"), "prefix_caching": _("Prefix-Caching"),
        "attention_backend": _("Attention-Backend"), "memory_budget_fraction": _("Speicherbudget"),
        "runtime_version": _("Runtime-Version"), "residency": _("KV-Residenz"),
    }
    rows = []
    for key, label in labels.items():
        item = kv_cache.get(key)
        value = item.get("value") if isinstance(item, dict) else item
        source = (item.get("source") or item.get("status") or item.get("reason") or "unknown") if isinstance(item, dict) else ""
        if value is not None:
            if key == "memory_allocation" and value is not None:
                value = human_bytes(value)
            elif key == "memory_budget_fraction" and value is not None:
                value = f"{float(value):.2%}"
            rows.append(f"<tr><td>{esc(label)}</td><td>{esc(value) if value is not None else '—'}</td><td>{esc(source)}</td></tr>")
    if not rows:
        return ""
    return f"<h4>{_('Effektive KV-Cache-Konfiguration')}</h4><div class='table-wrap'><table><thead><tr><th>{_('Feld')}</th><th>{_('Wert')}</th><th>{_('Quelle')}</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"

CSS = r"""
:root { color-scheme: light dark; --fg:#15202b; --muted:#5d6b78; --line:#d8dee4; --soft:#f5f7f9;
        --accent:#1769aa; --good:#177245; --bad:#a12622; --warn:#8a5a11; --bg:#fff; --th:#eef2f6; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e3eaef; --muted:#9fb0bb; --line:#2b3841; --soft:#18222a; --accent:#5fb3d4;
          --good:#5fbf8b; --bad:#e2806c; --warn:#d7a94f; --bg:#0f161b; --th:#1c2831; }
}
* { box-sizing: border-box; } body { margin:0; font-family: Inter, Segoe UI, Arial, sans-serif; color:var(--fg); background:var(--bg); }
main { max-width: 1180px; margin: 0 auto; padding: 36px 28px 64px; } h1 { font-size: 32px; margin: 0 0 4px; }
h2 { margin-top: 34px; padding-bottom: 8px; border-bottom:1px solid var(--line); } h3 { margin-top: 26px; } p { line-height:1.5; }
.muted { color:var(--muted); } .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin:20px 0; }
.card { border:1px solid var(--line); border-radius:10px; padding:14px; background:var(--soft); } .card .k { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
.card .v { font-size:19px; font-weight:650; margin-top:4px; word-break:break-word; }
.table-wrap { overflow-x:auto; } table { width:100%; border-collapse:collapse; margin:12px 0 24px; font-size:14px; }
th,td { border:1px solid var(--line); padding:8px 10px; text-align:left; vertical-align:top; } th { background:var(--th); }
td.num,th.num { text-align:right; font-variant-numeric:tabular-nums; } .status-ok { color:var(--good); font-weight:650; }
.status-failed { color:var(--bad); font-weight:650; } .status-timeout { color:var(--warn); font-weight:650; }
code { background:var(--th); border-radius:4px; padding:1px 5px; } .small { font-size:12px; }
.notice { border-left:4px solid var(--accent); background:var(--soft); padding:10px 14px; margin:16px 0; }
.warn { border-left:4px solid var(--warn); background:var(--soft); padding:10px 14px; margin:16px 0; }
.warn ul { margin:6px 0 0 18px; padding:0; } .warn li { margin:3px 0; }
@media print { main { max-width:none; padding:12mm; } .no-print { display:none; } }
"""


def esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def fnum(v: Any, digits: int = 2) -> str:
    try:
        if v is None:
            return "—"
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def fms(seconds: Any) -> str:
    """Sekunden als Millisekunden. Fehlende Werte bleiben leer statt 0,00."""
    if seconds is None:
        return "—"
    try:
        return f"{float(seconds) * 1000:.2f}"
    except (TypeError, ValueError):
        return "—"


def status_cell(status: str | None) -> str:
    cls = {
        "ok": "status-ok",
        "timeout": "status-timeout",
        "partial": "status-timeout",
        "skipped_capacity": "status-timeout",
    }.get(str(status), "status-failed")
    label = {
        "ok": _("OK"),
        "timeout": _("Zeitueberschreitung"),
        "failed": _("Fehler"),
        "partial": _("Teilweise"),
        "skipped_capacity": _("Kapazitaetsgrenze"),
    }.get(str(status), str(status))
    return f"<span class='{cls}'>{esc(label)}</span>"


def _gpu_text(hw: dict[str, Any]) -> str:
    gpus = hw.get("gpus") or []
    if not gpus:
        return _("Keine GPU erkannt")
    parts = []
    for g in gpus:
        vram = g.get("memory.total")
        vram_text = f"{fnum(vram, 0)} MiB VRAM" if vram else _("VRAM unbekannt")
        note = "" if g.get("telemetry") == "nvml" else _(" · keine Telemetrie")
        parts.append(f"{esc(g.get('vendor') or '')} {esc(g.get('name'))} ({vram_text}{note})")
    return "<br>".join(parts)


def _memory_bandwidth_block(summary: dict[str, Any]) -> str:
    """Render capacity and run observations separately; they are not comparable."""
    hardware = summary.get("hardware") or {}
    domains = hardware.get("memory_domains") or []
    telemetry = (summary.get("telemetry") or {}).get("memory_bandwidth") or []
    if not domains and not telemetry:
        return ""
    rows: list[str] = []
    for domain in domains:
        bandwidth = domain.get("bandwidth") or {}
        theoretical = bandwidth.get("theoretical") or {}
        operating = bandwidth.get("provider_operating") or {}
        def value(item: Any) -> str:
            if not isinstance(item, dict):
                return f"{fnum(item)} GB/s" if item is not None else "unavailable"
            if item.get("value") is not None:
                return f"{fnum(item.get('value'))} GB/s"
            return esc(item.get("status") or item.get("reason") or "unavailable")
        rows.append(
            f"<tr><td>{esc(domain.get('id'))}</td><td>{esc(domain.get('vendor'))}</td>"
            f"<td>{value(theoretical)}</td><td>{value(operating)}</td></tr>"
        )
    capacity = "" if not rows else (
        "<h3>Memory bandwidth capacity</h3><div class='table-wrap'><table><thead><tr>"
        "<th>Domain</th><th>Vendor</th><th>Theoretical/spec</th><th>Provider operating ceiling</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )
    observed: list[str] = []
    for row in telemetry:
        item = row.get("observed_during_benchmark") or {}
        if isinstance(item, dict):
            text = f"{fnum(item.get('value'))} GB/s" if item.get("value") is not None else esc(item.get("reason") or "unavailable")
        else:
            text = f"{fnum(item)} GB/s" if item is not None else "unavailable"
        observed.append(f"<tr><td>{esc(row.get('domain_id'))}</td><td>{esc(row.get('scope'))}</td><td>{text}</td></tr>")
    runtime = "" if not observed else (
        "<h3>Run telemetry (experimental)</h3><p class='muted'>Observed system traffic is not process-exclusive or effective bandwidth.</p>"
        "<div class='table-wrap'><table><thead><tr><th>Domain</th><th>Scope</th><th>Observed traffic</th>"
        "</tr></thead><tbody>" + "".join(observed) + "</tbody></table></div>"
    )
    return "<h2>Memory bandwidth</h2>" + capacity + runtime


def _warnings_block(summary: dict[str, Any]) -> str:
    warnings = summary.get("warnings") or []
    if not warnings:
        return ""
    items = "".join(f"<li>{esc(w)}</li>" for w in warnings)
    return (
        f"<div class='warn'><strong>{_('Hinweise zu diesem Lauf')}</strong>"
        f"<ul>{items}</ul></div>"
    )


def _bench_table(profile: dict[str, Any]) -> str:
    rows_html: list[str] = []
    for kind, result in profile.get("benchmarks", {}).items():
        bench_rows = flatten_bench_rows(result)
        if not bench_rows:
            rows_html.append(
                f"<tr><td>{esc(kind)}</td><td>{status_cell(result.get('status'))}</td>"
                f"<td colspan='6'>{esc(result.get('error'))}</td></tr>"
            )
            continue
        row_status = "partial" if result.get("status") == "partial" else "ok"
        for row in bench_rows:
            rows_html.append(
                "<tr>"
                f"<td>{esc(kind)}</td><td>{status_cell(row_status)}</td>"
                f"<td>{esc(row.get('test'))}</td>"
                f"<td class='num'><strong>{fnum(row.get('avg_ts'))}</strong></td>"
                f"<td class='num'>{fnum(row.get('stddev_ts'))}</td>"
                f"<td class='num'>{esc(row.get('n_prompt'))}</td>"
                f"<td class='num'>{esc(row.get('n_gen'))}</td>"
                f"<td class='num'>{esc(row.get('n_depth'))}</td>"
                "</tr>"
            )
        if result.get("status") == "partial" and result.get("error"):
            rows_html.append(
                f"<tr><td>{esc(kind)}</td><td>{status_cell('partial')}</td>"
                f"<td colspan='6'>{esc(result.get('error'))}</td></tr>"
            )
    return (
        f"<div class='table-wrap'><table><thead><tr><th>{_('Bereich')}</th><th>{_('Status')}</th><th>{_('Test')}</th>"
        f"<th class='num'>{_('Tokens/s')}</th><th class='num'>{_('Stdabw.')}</th><th class='num'>{_('Prompt')}</th>"
        f"<th class='num'>{_('Gen.')}</th><th class='num'>{_('Depth')}</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table></div>"
    )


def _context_capability_block(capability: dict[str, Any] | None) -> str:
    if not capability:
        return ""

    maximum = capability.get("maximum_verified_context")
    failed = capability.get("first_failed_context")
    summary = (
        f"<p class='muted'><strong>{_('Maximal verifizierter Kontext')}:</strong> "
        f"{esc(maximum) if maximum is not None else '—'} {_('Tokens')}"
    )
    if failed is not None:
        summary += (
            f" · <strong>{_('Erste fehlgeschlagene Kontextstufe')}:</strong> "
            f"{esc(failed)} {_('Tokens')}"
        )
    summary += "</p>"

    rows_html: list[str] = []
    labels = {
        "pass": (_("OK"), "status-ok"),
        "oom": (_("Kapazitaetsgrenze"), "status-timeout"),
        "timeout": (_("Zeitueberschreitung"), "status-timeout"),
        "failed": (_("Fehler"), "status-failed"),
        "partial": (_("Teilweise"), "status-timeout"),
        "unknown": (_("unbekannt"), "status-failed"),
    }
    for row in capability.get("curve") or []:
        result = str(row.get("result") or "unknown")
        label, cls = labels.get(result, (result, "status-failed"))
        rows_html.append(
            "<tr>"
            f"<td class='num'>{esc(row.get('populated_context'))}</td>"
            f"<td class='num'>{fnum(row.get('prefill_tps'))}</td>"
            f"<td class='num'>{fnum(row.get('decode_tps'))}</td>"
            f"<td class='num'>{fnum(row.get('combined_tps'))}</td>"
            f"<td><span class='{cls}'>{esc(label)}</span></td>"
            "</tr>"
        )

    if not rows_html:
        return f"<h3>{_('Kontext-Kapazitaet')}</h3>{summary}"

    return (
        f"<h3>{_('Kontext-Kapazitaet')}</h3>{summary}"
        f"<div class='table-wrap'><table><thead><tr>"
        f"<th class='num'>{_('Kontexttiefe')}</th>"
        f"<th class='num'>{_('Prefill Tokens/s')}</th>"
        f"<th class='num'>{_('Decode Tokens/s')}</th>"
        f"<th class='num'>{_('Kombiniert Tokens/s')}</th>"
        f"<th>{_('Ergebnis')}</th>"
        f"</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def _telemetry_table(profile: dict[str, Any]) -> str:
    rows = []
    for kind, result in profile.get("benchmarks", {}).items():
        t = result.get("telemetry") or {}
        gpus = t.get("gpus") or [{}]
        for gpu in gpus:
            rows.append(
                "<tr>"
                f"<td>{esc(kind)}</td>"
                f"<td class='num'>{esc(gpu.get('index', 0))}</td>"
                f"<td class='num'>{fnum(t.get('avg_cpu_percent'))}%</td>"
                f"<td class='num'>{fnum(t.get('max_cpu_percent'))}%</td>"
                f"<td class='num'>{human_bytes(t.get('max_ram_used_bytes'))}</td>"
                f"<td class='num'>{fnum(gpu.get('avg_util_gpu_percent'))}%</td>"
                f"<td class='num'>{human_bytes(gpu.get('max_memory_used_bytes'))}</td>"
                f"<td class='num'>{fnum(gpu.get('avg_power_w'))} W</td>"
                f"<td class='num'>{fnum(gpu.get('max_temperature_c'), 0)} °C</td>"
                "</tr>"
            )
    return (
        f"<div class='table-wrap'><table><thead><tr><th>{_('Bereich')}</th><th class='num'>{_('GPU')}</th>"
        f"<th class='num'>{_('CPU Ø')}</th><th class='num'>{_('CPU Max')}</th><th class='num'>{_('RAM Max')}</th>"
        f"<th class='num'>{_('GPU Ø')}</th><th class='num'>{_('VRAM Max')}</th><th class='num'>{_('GPU Power Ø')}</th>"
        f"<th class='num'>{_('Temp Max')}</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _system_power_table(profile: dict[str, Any]) -> str:
    rows = system_power_rows(profile)
    if not rows:
        return ""
    body = "".join(
        "<tr>"
        f"<td>{esc(kind)}</td>"
        f"<td>{esc(component)}</td>"
        f"<td>{esc(metric)}</td>"
        f"<td class='num'>{esc(value)}</td>"
        "</tr>"
        for kind, component, metric, value in rows
    )
    return (
        f"<h4>{esc(_('System Power & Thermals'))}</h4>"
        "<div class='table-wrap'><table><thead><tr>"
        f"<th>{_('Bereich')}</th><th>{_('Komponente')}</th>"
        f"<th>{_('Messwert')}</th><th class='num'>{_('Wert')}</th>"
        f"</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _calibration_label(cal: dict[str, Any] | None) -> str:
    if not isinstance(cal, dict) or not cal.get("records"):
        return ""
    if cal.get("verified"):
        tok = cal.get("tokenizer") or {}
        name = tok.get("name") or _("Tokenizer")
        return f"{_('Token-Kalibrierung')}: {_('verifiziert')} ({name})"
    states = cal.get("states") or {}
    state = next(iter(states), "unverified")
    reason = cal.get("reason") or (cal.get("sample_record") or {}).get("reason") or ""
    label = {
        "truncated": _("gekuerzt"),
        "mismatch": _("Abweichung"),
        "unverified": _("nicht verifiziert"),
    }.get(state, state)
    return f"{_('Token-Kalibrierung')}: {label}" + (f" ({reason})" if reason else "")


def _endpoint_table(ep: dict[str, Any]) -> str:
    if not ep:
        return ""
    if ep.get("status") != "ok":
        return f"<p class='status-failed'>{_('Endpoint-Test fehlgeschlagen')}: {esc(ep.get('error'))}</p>"
    settings = ep.get("settings") or {}
    load_mode = ep.get("load_mode") or settings.get("load_mode") or "closed_loop"
    rm = ep.get("request_metrics") or {}
    sched = ep.get("scheduling") or {}
    cal = ep.get("token_calibration")
    has_track_a = bool(rm or sched or cal or any(lv.get("rate_rps") is not None for lv in ep.get("levels", [])))

    head = (
        f"<p class='muted small'>{_('Profil')}: <code>{esc(ep.get('profile'))}</code> · "
        f"{_('Lastprofil')}: <code>{esc(load_mode)}</code> · "
        f"max_tokens {esc(settings.get('max_tokens'))} · seed {esc(settings.get('seed'))} · "
        f"ignore_eos {esc(settings.get('ignore_eos'))} · "
        f"Warmup {esc((ep.get('warmup') or {}).get('requests'))} {_('Requests (verworfen)')}</p>"
    )

    notes: list[str] = []
    if sched.get("generator_saturated"):
        reasons = ", ".join(str(r) for r in (sched.get("saturation_reasons") or []))
        notes.append(
            f"<p class='status-timeout'>{_('Warnung: Lastgenerator gesaettigt')} "
            f"({esc(reasons)}; {_('verpasste Ankuenfte')}: {esc(sched.get('missed_arrivals', 0))}, "
            f"max Lag: {fms(sched.get('max_dispatch_lag_s'))} ms)</p>"
        )
    if rm:
        reqs = rm.get("requests") or {}
        gp = rm.get("goodput") or {}
        tp = rm.get("throughput") or {}
        slo_line = (
            f"{_('SLO')}: {esc(reqs.get('slo_pass', 0))} {_('bestanden')}, "
            f"{esc(reqs.get('slo_fail', 0))} {_('fehlgeschlagen')}, "
            f"{esc(reqs.get('slo_unverifiable', 0))} {_('nicht pruefbar')} "
            f"({esc(reqs.get('warmup_excluded', 0))} {_('Warmup ausgeschlossen')})"
        )
        gp_line = (
            f"{_('Request-Goodput')}: {fnum(gp.get('requests_per_s'))} req/s · "
            f"{_('Token-Goodput')}: {fnum(gp.get('output_tokens_per_s'))} tok/s · "
            f"{_('Gesamtdurchsatz')}: {fnum(tp.get('total_output_tokens_per_s'))} tok/s"
        )
        notes.append(f"<p class='muted small'>{slo_line}<br>{gp_line}</p>")
    cal_text = _calibration_label(cal)
    if cal_text:
        notes.append(f"<p class='muted small'>{esc(cal_text)}</p>")
    replay_info = ep.get("trace_replay") or {}
    if replay_info.get("manifest"):
        mf = replay_info["manifest"]
        st = replay_info.get("stats") or {}
        notes.append(
            f"<p class='muted small'>{_('Trace-Replay')}: {esc(mf.get('file'))} "
            f"({esc(mf.get('entries'))} Requests, sha256 <code>{esc(str(mf.get('sha256') or '')[:12])}</code>, "
            f"within_tolerance={esc(st.get('within_tolerance'))}, all_accounted={esc(st.get('all_accounted'))})</p>"
        )

    rows = []
    for x in ep.get("levels", []):
        note = f"<br><span class='small status-timeout'>{esc(x.get('note'))}</span>" if x.get("note") else ""
        lv_rm = x.get("request_metrics") or {}
        lv_lat = lv_rm.get("latency") or {}
        lv_gp = lv_rm.get("goodput") or {}
        ttft = lv_lat.get("ttft_s") or {}
        tpot = lv_lat.get("tpot_s") or {}
        e2e = lv_lat.get("e2e_s") or {}
        p50 = ttft.get("p50") if ttft.get("p50") is not None else x.get("ttft_p50_seconds")
        p95 = ttft.get("p95") if ttft.get("p95") is not None else x.get("ttft_p95_seconds")
        load_label = (
            f"{fnum(x.get('rate_rps'), 2)} RPS"
            if x.get("rate_rps") is not None
            else str(x.get("concurrency"))
        )
        if has_track_a:
            rows.append(
                "<tr>"
                f"<td class='num'>{esc(load_label)}</td>"
                f"<td class='num'>{esc(x.get('successful'))}/{esc(x.get('requests'))}{note}</td>"
                f"<td class='num'><strong>{fnum(x.get('system_tps'))}</strong></td>"
                f"<td class='num'>{fnum(lv_gp.get('output_tokens_per_s'))}</td>"
                f"<td class='num'>{fms(p50)}</td>"
                f"<td class='num'>{fms(p95)}</td>"
                f"<td class='num'>{fms(ttft.get('p99'))}</td>"
                f"<td class='num'>{fms(tpot.get('p95'))}</td>"
                f"<td class='num'>{fnum(e2e.get('p95'))}</td>"
                "</tr>"
            )
        else:
            rows.append(
                "<tr>"
                f"<td class='num'>{esc(x.get('concurrency'))}</td>"
                f"<td class='num'>{esc(x.get('successful'))}/{esc(x.get('requests'))}{note}</td>"
                f"<td class='num'><strong>{fnum(x.get('system_tps'))}</strong></td>"
                f"<td class='num'>{fnum(x.get('avg_interactivity_tps'))}</td>"
                f"<td class='num'>{fms(p50)}</td>"
                f"<td class='num'>{fms(p95)}</td>"
                "</tr>"
            )
    if has_track_a:
        table = (
            f"<div class='table-wrap'><table><thead><tr><th class='num'>{_('Last / Concurrency')}</th>"
            f"<th class='num'>{_('Erfolgreich')}</th><th class='num'>{_('System TPS')}</th>"
            f"<th class='num'>{_('Goodput TPS')}</th><th class='num'>{_('TTFT P50 ms')}</th>"
            f"<th class='num'>{_('TTFT P95 ms')}</th><th class='num'>{_('TTFT P99 ms')}</th>"
            f"<th class='num'>{_('TPOT P95 ms')}</th><th class='num'>{_('E2E P95 s')}</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )
    else:
        table = (
            f"<div class='table-wrap'><table><thead><tr><th class='num'>{_('Concurrency')}</th>"
            f"<th class='num'>{_('Erfolgreich')}</th><th class='num'>{_('System TPS')}</th>"
            f"<th class='num'>{_('TPS/Request')}</th><th class='num'>{_('TTFT P50 ms')}</th>"
            f"<th class='num'>{_('TTFT P95 ms')}</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
        )
    return head + "".join(notes) + table


def _soak_table(soak_runs: list[dict[str, Any]]) -> str:
    if not soak_runs:
        return ""
    rows = []
    for run in soak_runs:
        if run.get("status") != "ok":
            rows.append(
                f"<tr><td>{esc(run.get('label'))}</td>"
                f"<td colspan='6'>{status_cell(run.get('status'))} {esc(run.get('error'))}</td></tr>"
            )
            continue
        for path_label, path_data in (("CPU", run.get("cpu") or {}), ("GPU", run.get("gpu") or {})):
            throttle = (
                f"<span class='status-timeout'>{_('Ja')}</span>" if path_data.get("throttling_suspected") else _("Nein")
            )
            rows.append(
                "<tr>"
                f"<td>{esc(run.get('label'))}</td>"
                f"<td>{esc(path_label)}</td>"
                f"<td class='num'>{fnum(path_data.get('avg_tps'))}</td>"
                f"<td class='num'>{fnum(path_data.get('early_window_avg_tps'))}</td>"
                f"<td class='num'>{fnum(path_data.get('late_window_avg_tps'))}</td>"
                f"<td class='num'>{esc(path_data.get('successful', 0))}/{esc(path_data.get('requests', 0))}</td>"
                f"<td>{throttle}</td>"
                "</tr>"
            )
    temp_parts = []
    for run in soak_runs:
        for gpu in (run.get("telemetry") or {}).get("gpus") or []:
            if gpu.get("max_temperature_c"):
                temp_parts.append(f"{esc(run.get('label'))}: GPU {esc(gpu.get('index', 0))} {fnum(gpu.get('max_temperature_c'), 0)} °C")
    temp_note = f"<p class='muted small'>{_('Maximaltemperatur waehrend der Dauerlast: ')} {', '.join(temp_parts)}</p>" if temp_parts else ""
    return (
        f"<div class='table-wrap'><table><thead><tr><th>{_('Dauer')}</th><th>{_('Pfad')}</th>"
        f"<th class='num'>{_('Ø Tokens/s')}</th><th class='num'>{_('Frueh')}</th><th class='num'>{_('Spaet')}</th>"
        f"<th class='num'>{_('Erfolgreich')}</th><th>{_('Throttling')}</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table></div>" + temp_note
    )


def _provenance_block(summary: dict[str, Any]) -> str:
    rows = condition_rows(summary)
    cells = "".join(
        f"<tr><th>{esc(k)}</th><td><code>{esc(v)}</code></td></tr>" for k, v in rows
    )
    return (
        f"<h2>{_('Nachweis der Testbedingungen')}</h2>"
        f"<p class='muted'>{_('Diese Angaben muessen auf allen verglichenen Servern uebereinstimmen. ')}"
        "<code>llmbench compare</code> {_('prueft das automatisch.')}</p>"
        f"<div class='table-wrap'><table><tbody>{cells}</tbody></table></div>"
    )


def _value_provenance_block(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    rendered = []
    for row in rows:
        evidence = row.get("evidence") or {}
        detail = " · ".join(str(evidence[k]) for k in ("method", "reference", "provider") if evidence.get(k))
        origin = row.get("source") or row.get("status") or "unknown"
        origin_label = {
            "requested": _("angefordert"), "defaulted": _("voreingestellt"),
            "detected": _("erkannt"), "calculated": _("berechnet"),
            "measured": _("gemessen"), "verified": _("verifiziert"),
            "unknown": _("unbekannt"), "unavailable": _("nicht verfuegbar"),
        }.get(str(origin), str(origin))
        rendered.append(
            f"<tr><td>{esc(row.get('path'))}</td><td>{esc(row.get('value'))} {esc(row.get('unit') or '')}</td>"
            f"<td>{esc(origin_label)}</td><td>{esc(detail or row.get('reason') or '')}</td></tr>"
        )
    return (
        f"<h2>{_('Wert-Provenienz')}</h2><div class='table-wrap'><table><thead><tr>"
        f"<th>{_('Feld')}</th><th>{_('Wert')}</th><th>{_('Quelle')}</th><th>{_('Evidenz')}</th>"
        f"</tr></thead><tbody>{''.join(rendered)}</tbody></table></div>"
    )


def generate_run_html(summary: dict[str, Any], path: str | Path) -> None:
    value_provenance = provenance_rows(summary)
    persisted_summary = summary
    summary = scalar_summary(summary)
    hw = summary.get("hardware", {})
    cards = [
        (_("Server"), summary.get("server_name")),
        (_("CPU"), hw.get("cpu", {}).get("name")),
        (_("RAM"), human_bytes(hw.get("memory", {}).get("total_bytes"))),
        (_("GPU"), _gpu_text(hw)),
    ]
    project = str(summary.get("project") or "").strip()
    prefix = f"{_('Projekt')}: {esc(project)} · " if project and project not in ("LLM Server Benchmark", "Firmenweiter LLM Server Benchmark") else ""
    body = [
        "<!doctype html><html lang='de'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{esc(summary.get('server_name'))} – LLM Benchmark</title><style>{CSS}</style>",
        "</head><body><main>",
        f"<h1>{_('LLM Server Benchmark')} – {esc(summary.get('server_name'))}</h1>",
        f"<p class='muted'>{prefix}{_('Start')}: {esc(summary.get('started_at'))} "
        f"· {_('Energieplan')}: {esc(hw.get('power_scheme') or _('unbekannt'))}</p>",
        "<div class='cards'>",
    ]
    for k, v in cards:
        body.append(
            f"<div class='card'><div class='k'>{esc(k)}</div>"
            f"<div class='v'>{v if k == _('GPU') else esc(v)}</div></div>"
        )
    body.append("</div>")
    body.append(_memory_bandwidth_block(summary))
    body.append(_warnings_block(summary))
    body.append(
        f"<div class='notice'>{_('Tokens/s aus <code>llama-bench</code> messen die Inferenzkernleistung ')}"
        f"{_('ohne Tokenisierung und Sampling. Endpoint-Tests messen zusaetzlich reale ')}"
        f"{_('Server-Interaktivitaet und TTFT.')}</div>"
    )
    body.append(_provenance_block(summary))
    body.append(_value_provenance_block(value_provenance))

    for model_index, m in enumerate(summary.get("models", [])):
        meta = m.get("model", {})
        body.append(f"<h2>{esc(meta.get('name'))}</h2>")
        if m.get("status") == "failed":
            body.append(f"<p class='status-failed'>{esc(m.get('error'))}</p>")
            continue
        body.append("<div class='cards'>")
        body.append(
            f"<div class='card'><div class='k'>{_('GGUF-Groesse')}</div>"
            f"<div class='v'>{human_bytes(meta.get('size_bytes'))}</div></div>"
        )
        sha = meta.get("sha256") or _("nicht berechnet")
        body.append(
            f"<div class='card'><div class='k'>SHA256</div>"
            f"<div class='v small'><code>{esc(sha[:32])}{'…' if len(sha) > 32 else ''}</code></div></div>"
        )
        body.append(
            f"<div class='card'><div class='k'>{_('Quality Gate')}</div>"
            f"<div class='v'>{esc(meta.get('quality_gate') or _('nicht bewertet'))}</div></div></div>"
        )
        for profile_index, profile in enumerate(m.get("profiles", [])):
            body.append(f"<h3>{_('Profil')}: {esc(profile.get('name'))}</h3>")
            s = profile.get("settings", {})
            body.append(
                f"<p class='muted'>GPU-Layer: <code>{esc(s.get('gpu_layers'))}</code> · "
                f"Threads: <code>{esc(s.get('threads', 'auto'))}</code></p>"
            )
            body.append(_bench_table(profile))
            body.append(_context_capability_block(profile.get("context_capability")))
            raw_profiles = ((persisted_summary.get("models") or [])[model_index].get("profiles") or [])
            raw_profile = raw_profiles[profile_index] if profile_index < len(raw_profiles) else profile
            body.append(_kv_cache_block(raw_profile.get("kv_cache")))
            body.append(f"<h3>{_('Hardware-Telemetrie')}</h3>")
            body.append(_telemetry_table(profile))
            body.append(_system_power_table(profile))
        if m.get("endpoint"):
            body.append(f"<h3>{_('Endpoint-/Multi-User-Test')}</h3>")
            body.append(_endpoint_table(m["endpoint"]))
        if m.get("soak"):
            body.append(f"<h3>{_('Dauerlast-Test (CPU + GPU gleichzeitig)')}</h3>")
            body.append(_soak_table(m["soak"]))

    body.append(f"<p class='muted small'>{_('Erzeugt mit llm-server-benchmark.')}</p></main></body></html>")
    Path(path).write_text("".join(body), encoding="utf-8")
