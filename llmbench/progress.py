"""Fortschrittsanzeige waehrend eines Benchmarklaufs.

Die Statuszeile wird mit einem Wagenruecklauf ueberschrieben statt mit
ANSI-Steuerzeichen. Das funktioniert auch in der klassischen Windows-Konsole,
in der die Terminalsteuerung nicht immer aktiv ist.

Ohne Terminal (Umleitung in eine Datei, Aufruf aus einem anderen Programm)
schaltet die Anzeige selbsttaetig auf einzelne Zeilen um, damit im Log nicht
tausende Fortschrittszeilen landen.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from collections.abc import Sequence
from typing import Any, TextIO

from .i18n import _


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--"
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _human_gib(value: float | int | None) -> str:
    if not value:
        return "—"
    return f"{float(value) / (1024 ** 3):.1f}"


def telemetry_line(sample: dict[str, Any] | None) -> str:
    """Kurzfassung eines Telemetrie-Samples fuer die Statuszeile."""
    if not sample:
        return ""
    parts: list[str] = []
    cpu = sample.get("cpu_percent")
    if cpu is not None:
        parts.append(f"CPU {float(cpu):.0f}%")
    gpus = sample.get("gpus") or []
    if gpus:
        gpu = gpus[0]
        util = gpu.get("util_gpu_percent")
        if util is not None:
            parts.append(f"GPU {float(util):.0f}%")
        used = gpu.get("memory_used_bytes")
        total = gpu.get("memory_total_bytes")
        if used and total:
            parts.append(f"{_human_gib(used)}/{_human_gib(total)} GiB")
        power = gpu.get("power_w")
        if power:
            parts.append(f"{float(power):.0f} W")
        temp = gpu.get("temperature_c")
        if temp:
            parts.append(f"{float(temp):.0f} °C")
    elif sample.get("ram_percent") is not None:
        parts.append(f"RAM {float(sample['ram_percent']):.0f}%")
    return " · ".join(parts)


def telemetry_segments(sample: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Telemetrie als benannte Teilstuecke (Schluessel, Text), damit die Statuszeile
    bei schmalem Terminal gezielt einzelne Teile weglassen kann."""
    if not sample:
        return []
    segments: list[tuple[str, str]] = []
    cpu = sample.get("cpu_percent")
    if cpu is not None:
        segments.append(("cpu", f"CPU {float(cpu):.0f}%"))
    gpus = sample.get("gpus") or []
    if gpus:
        gpu = gpus[0]
        util = gpu.get("util_gpu_percent")
        if util is not None:
            segments.append(("gpu", f"GPU {float(util):.0f}%"))
        used = gpu.get("memory_used_bytes")
        total = gpu.get("memory_total_bytes")
        if used and total:
            segments.append(("vram", f"{_human_gib(used)}/{_human_gib(total)} GiB"))
        power = gpu.get("power_w")
        if power:
            segments.append(("power", f"{float(power):.0f} W"))
        temp = gpu.get("temperature_c")
        if temp:
            segments.append(("temp", f"{float(temp):.0f} °C"))
    elif sample.get("ram_percent") is not None:
        segments.append(("ram", f"RAM {float(sample['ram_percent']):.0f}%"))
    return segments


_LLAMA_BENCH_NOTE = re.compile(r"benchmark\s+(\d+)\s*/\s*(\d+)\s*:\s*(.*)", re.IGNORECASE)
_LLAMA_BENCH_RUN = re.compile(r"(\w[\w ]*?)\s+run\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


def parse_phase(note: str) -> tuple[str, float | None]:
    """Uebersetzt die Rohmeldung von llama-bench in Anzeigetext und Teilfortschritt (0..1).

    ``llama-bench: benchmark 9/12: depth run 1/10`` wird zu ``Messung 9/12``
    mit Teilfortschritt 0.75. Unbekannte Meldungen bleiben unveraendert und
    liefern keinen Teilfortschritt.
    """
    match = _LLAMA_BENCH_NOTE.search(note or "")
    if not match:
        return (note or "").strip(), None
    index, count = int(match.group(1)), int(match.group(2))
    fraction = None
    text = _("Messung {index}/{count}").format(index=index, count=count)
    if count > 0:
        fraction = max(0.0, min(1.0, index / count))
    run = _LLAMA_BENCH_RUN.search(match.group(3))
    if run:
        text += " · " + _("Durchlauf {index}/{count}").format(index=int(run.group(2)), count=int(run.group(3)))
    return text, fraction


def render_bar(fraction: float, width: int = 16, *, unicode_ok: bool = True) -> str:
    """Fortschrittsbalken fester Breite; ASCII-Ersatz, wenn das Terminal kein Unicode kann."""
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    full, empty = ("█", "░") if unicode_ok else ("#", "-")
    return full * filled + empty * (width - filled)


def fit_segments(segments: Sequence[tuple[int, str]], width: int, separator: str = " · ") -> str:
    """Setzt eine Zeile aus ``(Prioritaet, Text)``-Teilen zusammen, ohne ``width`` zu ueberschreiten.

    Teile mit kleinerer Prioritaetszahl bleiben zuerst erhalten; passt ein Teil nicht mehr,
    entfallen auch alle mit niedrigerer Prioritaet. Die Reihenfolge der Ausgabe entspricht
    der Reihenfolge der Eingabe. Passt nicht einmal das wichtigste Teil,
    wird es gekuerzt.
    """
    order = sorted(range(len(segments)), key=lambda i: (segments[i][0], i))
    chosen: set[int] = set()
    used = 0
    for index in order:
        text = segments[index][1]
        extra = len(text) + (len(separator) if chosen else 0)
        if used + extra > width:
            break  # was nicht mehr passt, macht auch alles mit niedrigerer Prioritaet ueberfluessig
        chosen.add(index)
        used += extra
    if not chosen:
        return segments[0][1][: max(0, width - 1)] + "…" if segments else ""
    return separator.join(segments[i][1] for i in sorted(chosen))


class Reporter:
    """Gemeinsame Basis. Ohne Terminal wird nur zeilenweise berichtet."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = stream or sys.stdout
        self.total_tests = 0
        self.finished_tests = 0
        self._durations: dict[str, list[float]] = {}
        self._current_started: float | None = None
        self._current_label = ""
        self._current_kind = ""
        self._planned: list[str] = []

    # ------------------------------------------------------------- Lebenslauf

    def run_started(
        self, server_name: str, total_tests: int, planned_kinds: Sequence[str] | None = None
    ) -> None:
        """``planned_kinds`` ist die Testart jedes geplanten Einzeltests in Reihenfolge.

        Damit rechnet die Restzeit jeden noch offenen Test mit der Dauer seiner eigenen
        Art statt mit der des laufenden. Stimmt die Laenge nicht mit ``total_tests``
        ueberein, wird der Plan ignoriert.
        """
        self.total_tests = total_tests
        self._planned = list(planned_kinds) if planned_kinds and len(planned_kinds) == total_tests else []
        self._write_line(f"Benchmark auf {server_name}: {total_tests} Einzeltests")

    def test_started(self, model: str, profile: str, kind: str) -> None:
        self._current_started = time.perf_counter()
        self._current_kind = kind
        self._current_label = f"{model} · {profile} · {kind}"
        self._write_line(f"[{self.finished_tests + 1}/{self.total_tests}] {self._current_label}")

    def progress(self, note: str = "", sample: dict[str, Any] | None = None) -> None:
        """Zwischenstand. Wird ohne Terminal bewusst verworfen."""

    def test_finished(self, status: str, rows: list[dict[str, Any]], error: str | None = None) -> None:
        elapsed = time.perf_counter() - (self._current_started or time.perf_counter())
        self._durations.setdefault(self._current_kind, []).append(elapsed)
        self.finished_tests += 1
        self._clear()
        if status in {"ok", "partial"} and rows:
            prefix = _("Teilweise") + ": " if status == "partial" else ""
            for row in rows:
                self._write_line(
                    f"    {prefix}{row.get('test', '?'):<22} "
                    f"{float(row.get('avg_ts') or 0):>10.2f} t/s"
                    f"   ±{float(row.get('stddev_ts') or 0):.2f}"
                )
            if status == "partial" and error:
                self._write_line(f"    {_('Kapazitaetsgrenze')}: {error}")
        else:
            labels = {
                "timeout": _("Zeitueberschreitung"),
                "skipped_capacity": _("Kapazitaetsgrenze"),
            }
            label = labels.get(status, _("Fehler"))
            self._write_line(f"    {label}: {error or 'unbekannt'}")

    def note(self, text: str) -> None:
        self._clear()
        self._write_line(f"    {text}")

    def run_finished(self) -> None:
        self._clear()

    # -------------------------------------------------------------- Restzeit

    def remaining_seconds(self) -> float | None:
        """Hochrechnung anhand der bisher gemessenen Dauern.

        Gemittelt wird je Testart: ein Long-Context-Test dauert um ein
        Vielfaches laenger als ein Prompt-Test, ein Gesamtmittel waere
        deshalb deutlich daneben.
        """
        if not self._durations or self.finished_tests >= self.total_tests:
            return None
        all_durations = [d for values in self._durations.values() for d in values]
        overall = sum(all_durations) / len(all_durations)
        if overall < 1.0:
            # Zu duenne Datenbasis. Eine Schaetzung von "00:00" waere
            # irrefuehrender als gar keine.
            return None
        per_kind = {k: self._typical_duration(v) for k, v in self._durations.items()}
        average = per_kind.get(self._current_kind, overall)

        # Der laufende Test zaehlt separat: von ihm ist nur noch der Rest offen.
        # Laeuft er bereits laenger als der Durchschnitt, wird er nicht negativ
        # gerechnet, sondern mit null Restdauer angesetzt.
        if self._planned:
            upcoming = self._planned[self.finished_tests + 1:]
            estimate = sum(per_kind.get(kind, overall) for kind in upcoming)
        else:
            estimate = max(0, self.total_tests - self.finished_tests - 1) * average
        if self._current_started is not None:
            running = time.perf_counter() - self._current_started
            estimate += max(0.0, average - running)
        else:
            estimate += average
        return estimate

    @staticmethod
    def _typical_duration(values: list[float]) -> float:
        """Gleitender Mittelwert mit Gewicht auf den juengsten Tests.

        Spaetere Modelle sind meist groesser und damit langsamer; der Gesamtmittelwert
        wuerde sie unterschaetzen.
        """
        weight = 0.5
        estimate = values[0]
        for value in values[1:]:
            estimate = weight * value + (1 - weight) * estimate
        return estimate

    # ---------------------------------------------------------------- Ausgabe

    def _write_line(self, text: str) -> None:
        self.stream.write(text + "\n")
        self.stream.flush()

    def _clear(self) -> None:
        pass


class LiveReporter(Reporter):
    """Statuszeile, die sich fortlaufend selbst ueberschreibt.

    Aufbau (von links): ``[Test/Gesamt]``, Gesamtbalken mit Prozent, Phase, Laufzeit des
    Tests, Restzeit, dann Telemetrie. Ist das Terminal zu schmal, fallen zuerst CPU,
    Temperatur und Leistung weg, die Restzeit und der Balken bleiben zuletzt.
    """

    MIN_INTERVAL = 0.2
    BAR_WIDTH = 16

    # Prioritaet je Teil: kleiner = bleibt laenger erhalten.
    _PRIORITY = {"head": 0, "bar": 0, "eta": 1, "phase": 2, "elapsed": 3, "gpu": 4, "vram": 4,
                 "power": 5, "temp": 6, "cpu": 7, "ram": 7}

    def __init__(self, stream: TextIO | None = None) -> None:
        super().__init__(stream)
        self._last_draw = 0.0
        self._line_length = 0
        self._note = ""
        self._phase_fraction: float | None = None

    def _width(self) -> int:
        try:
            return max(40, shutil.get_terminal_size(fallback=(100, 25)).columns - 1)
        except Exception:
            return 100

    def _unicode_ok(self) -> bool:
        encoding = getattr(self.stream, "encoding", None) or "utf-8"
        try:
            "█░…".encode(encoding)
        except (LookupError, UnicodeEncodeError):
            return False
        return True

    def _clear(self) -> None:
        if self._line_length:
            self.stream.write("\r" + " " * self._line_length + "\r")
            self.stream.flush()
            self._line_length = 0

    def abort(self) -> None:
        """Statuszeile entfernen, z. B. nach Strg+C, damit nichts an ihr klebt."""
        self._clear()

    def _draw(self, text: str) -> None:
        width = self._width()
        if len(text) > width:
            text = text[: width - 1] + "…"
        padding = max(0, self._line_length - len(text))
        self.stream.write("\r" + text + " " * padding)
        self.stream.flush()
        self._line_length = len(text)

    def test_started(self, model: str, profile: str, kind: str) -> None:
        self._note = ""
        self._phase_fraction = None
        super().test_started(model, profile, kind)
        self.progress()

    def overall_fraction(self) -> float:
        if self.total_tests <= 0:
            return 0.0
        current = self._phase_fraction or 0.0
        return max(0.0, min(1.0, (self.finished_tests + current) / self.total_tests))

    def status_line(self, sample: dict[str, Any] | None = None, now: float | None = None) -> str:
        """Die Statuszeile als Text, auf die Terminalbreite gekuerzt."""
        now = time.perf_counter() if now is None else now
        elapsed = now - (self._current_started or now)
        fraction = self.overall_fraction()
        segments: list[tuple[str, str]] = [
            ("head", f"[{min(self.finished_tests + 1, self.total_tests)}/{self.total_tests}]"),
            ("bar", f"{render_bar(fraction, self.BAR_WIDTH, unicode_ok=self._unicode_ok())} {fraction * 100:3.0f}%"),
        ]
        phase = self._phase_text()
        if phase:
            segments.append(("phase", phase))
        segments.append(("elapsed", _("laeuft {dauer}").format(dauer=format_duration(elapsed))))
        remaining = self.remaining_seconds()
        if remaining is not None:
            segments.append(("eta", _("noch ca. {dauer}").format(dauer=format_duration(remaining))))
        segments.extend(telemetry_segments(sample))
        indexed = [(self._PRIORITY.get(key, 8), text) for key, text in segments]
        return fit_segments(indexed, self._width())

    def _phase_text(self) -> str:
        if not self._note:
            return ""
        text, _fraction = parse_phase(self._note)
        return text

    def progress(self, note: str = "", sample: dict[str, Any] | None = None) -> None:
        if note:
            self._note = note
            _text, fraction = parse_phase(note)
            if fraction is not None:
                self._phase_fraction = fraction
        now = time.perf_counter()
        if now - self._last_draw < self.MIN_INTERVAL:
            return
        self._last_draw = now
        self._draw(self.status_line(sample, now))

    def run_finished(self) -> None:
        self._clear()


def make_reporter(force_plain: bool = False, stream: TextIO | None = None) -> Reporter:
    """Waehlt die passende Anzeige.

    Eine sich selbst ueberschreibende Zeile ergibt nur an einem echten
    Terminal Sinn. Bei Umleitung in eine Datei entstuenden daraus tausende
    unbrauchbare Zeilen.
    """
    stream = stream or sys.stdout
    if force_plain or os.environ.get("LLMBENCH_PLAIN_OUTPUT"):
        return Reporter(stream)
    try:
        interactive = stream.isatty()
    except Exception:
        interactive = False
    return LiveReporter(stream) if interactive else Reporter(stream)
