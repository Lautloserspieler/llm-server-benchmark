import io

from llmbench.progress import (
    LiveReporter,
    Reporter,
    format_duration,
    make_reporter,
    telemetry_line,
)


class FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_format_duration():
    assert format_duration(None) == "--:--"
    assert format_duration(0) == "00:00"
    assert format_duration(75) == "01:15"
    assert format_duration(3725) == "1:02:05"


def test_telemetry_line_uses_first_gpu():
    sample = {
        "cpu_percent": 42.4,
        "ram_percent": 60,
        "gpus": [
            {
                "util_gpu_percent": 97.5,
                "memory_used_bytes": 11 * 1024**3,
                "memory_total_bytes": 12 * 1024**3,
                "power_w": 186.2,
                "temperature_c": 71.0,
            }
        ],
    }
    line = telemetry_line(sample)
    assert "CPU 42%" in line
    assert "GPU 98%" in line
    assert "11.0/12.0 GiB" in line
    assert "186 W" in line
    assert "71 °C" in line


def test_telemetry_line_without_gpu_falls_back_to_ram():
    line = telemetry_line({"cpu_percent": 10, "ram_percent": 55, "gpus": []})
    assert "RAM 55%" in line
    assert "GPU" not in line


def test_telemetry_line_handles_missing_sample():
    assert telemetry_line(None) == ""


def test_make_reporter_needs_a_terminal():
    assert isinstance(make_reporter(stream=io.StringIO()), Reporter)
    assert not isinstance(make_reporter(stream=io.StringIO()), LiveReporter)
    assert isinstance(make_reporter(stream=FakeTty()), LiveReporter)


def test_make_reporter_honours_force_plain():
    assert not isinstance(make_reporter(force_plain=True, stream=FakeTty()), LiveReporter)


def test_live_reporter_overwrites_its_status_line():
    stream = FakeTty()
    reporter = LiveReporter(stream)
    reporter.run_started("SRV-A", 3)
    reporter.test_started("M", "Full-GPU", "prompt")
    reporter.MIN_INTERVAL = 0.0
    reporter.progress("2/5", {"cpu_percent": 50, "gpus": []})
    reporter.progress("3/5", {"cpu_percent": 51, "gpus": []})
    output = stream.getvalue()
    assert "\r" in output
    assert output.count("\n") <= 2  # nur die festen Zeilen, nicht je Fortschritt


def test_plain_reporter_writes_no_carriage_returns():
    stream = io.StringIO()
    reporter = Reporter(stream)
    reporter.run_started("SRV-A", 3)
    reporter.test_started("M", "Full-GPU", "prompt")
    reporter.progress("2/5", {"cpu_percent": 50, "gpus": []})
    assert "\r" not in stream.getvalue()


def test_finished_test_prints_its_result():
    stream = io.StringIO()
    reporter = Reporter(stream)
    reporter.run_started("SRV-A", 1)
    reporter.test_started("M", "Full-GPU", "generation")
    reporter.test_finished("ok", [{"test": "tg128", "avg_ts": 58.7, "stddev_ts": 0.4}])
    text = stream.getvalue()
    assert "tg128" in text
    assert "58.70" in text


def test_failed_test_is_named_as_such():
    stream = io.StringIO()
    reporter = Reporter(stream)
    reporter.run_started("SRV-A", 1)
    reporter.test_started("M", "Full-GPU", "long_context")
    reporter.test_finished("timeout", [], "zu wenig VRAM")
    assert "Zeitueberschreitung" in stream.getvalue()


def test_remaining_time_is_estimated_per_kind():
    """Ein Long-Context-Test dauert ein Vielfaches eines Prompt-Tests.
    Ein Gesamtmittel waere deshalb deutlich daneben."""
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV-A", 4)
    reporter._durations = {"prompt": [10.0], "long_context": [100.0]}
    reporter.finished_tests = 2

    reporter._current_kind = "long_context"
    reporter._current_started = None
    assert abs(reporter.remaining_seconds() - 200.0) < 1e-6

    reporter._current_kind = "prompt"
    assert abs(reporter.remaining_seconds() - 20.0) < 1e-6


def test_remaining_time_unknown_before_first_result():
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV-A", 4)
    assert reporter.remaining_seconds() is None


def test_remaining_time_is_none_when_done():
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV-A", 1)
    reporter._durations = {"prompt": [5.0]}
    reporter.finished_tests = 1
    assert reporter.remaining_seconds() is None


# ------------------------------------------------- Statuszeile (neu)

import time  # noqa: E402

import pytest  # noqa: E402

from llmbench.progress import (  # noqa: E402
    fit_segments,
    parse_phase,
    render_bar,
    telemetry_segments,
)


def test_parse_phase_translates_llama_bench_notes():
    text, fraction = parse_phase("llama-bench: benchmark 9/12: depth run 1/10")
    assert text == "Messung 9/12 · Durchlauf 1/10"
    assert fraction == pytest.approx(0.75)
    text, fraction = parse_phase("llama-bench: benchmark 3/12: warmup")
    assert text == "Messung 3/12" and fraction == pytest.approx(0.25)


def test_parse_phase_keeps_unknown_notes_and_has_no_fraction():
    assert parse_phase("Dauerlast short · noch 120s") == ("Dauerlast short · noch 120s", None)
    assert parse_phase("") == ("", None)
    text, fraction = parse_phase("benchmark 0/0: x")
    assert text == "Messung 0/0" and fraction is None


def test_render_bar_has_fixed_width_and_clamps():
    assert render_bar(0.5, 10) == "█████░░░░░"
    assert render_bar(-1, 4) == "░░░░" and render_bar(5, 4) == "████"
    assert render_bar(0.5, 4, unicode_ok=False) == "##--"


def test_fit_segments_drops_low_priority_parts_first_and_keeps_order():
    parts = [(0, "[6/18]"), (0, "████ 33%"), (2, "Messung 9/12"), (1, "noch ca. 15:37"), (7, "CPU 26%")]
    assert fit_segments(parts, 200) == "[6/18] · ████ 33% · Messung 9/12 · noch ca. 15:37 · CPU 26%"
    narrow = fit_segments(parts, 45)
    assert "noch ca. 15:37" in narrow and "CPU 26%" not in narrow
    assert narrow.index("[6/18]") < narrow.index("noch ca.")
    assert len(narrow) <= 45


def test_fit_segments_truncates_when_not_even_the_first_part_fits():
    assert fit_segments([(0, "abcdefghij")], 5) == "abcd…"
    assert fit_segments([], 10) == ""


def test_telemetry_segments_are_named_and_match_the_old_line():
    sample = {
        "cpu_percent": 26,
        "gpus": [
            {
                "util_gpu_percent": 96,
                "memory_used_bytes": 11.6 * 1024**3,
                "memory_total_bytes": 11.9 * 1024**3,
                "power_w": 50,
                "temperature_c": 45,
            }
        ],
    }
    segments = telemetry_segments(sample)
    assert [key for key, _text in segments] == ["cpu", "gpu", "vram", "power", "temp"]
    assert " · ".join(text for _key, text in segments) == telemetry_line(sample)
    assert telemetry_segments(None) == []
    assert telemetry_segments({"ram_percent": 40}) == [("ram", "RAM 40%")]


def _live(total=18, width=120, kinds=None):
    reporter = LiveReporter(FakeTty())
    reporter._width = lambda: width  # type: ignore[method-assign]
    reporter.run_started("SRV", total, kinds)
    return reporter


def test_status_line_shows_counter_bar_phase_and_telemetry():
    reporter = _live()
    reporter.finished_tests = 5
    reporter.test_started("Granite", "Full-GPU", "long_context")
    reporter.progress("llama-bench: benchmark 9/12: depth run 1/10", None)
    sample = {"cpu_percent": 26, "gpus": [{"util_gpu_percent": 96}]}
    line = reporter.status_line(sample)
    assert line.startswith("[6/18] · ")
    assert "Messung 9/12 · Durchlauf 1/10" in line and "GPU 96%" in line and "CPU 26%" in line
    # (5 + 0.75) / 18 = 31.9 %
    assert " 32%" in line


def test_status_line_never_exceeds_the_terminal_width_and_keeps_the_eta():
    reporter = _live(width=60, kinds=["prompt"] * 18)
    reporter.finished_tests = 5
    reporter._durations = {"prompt": [60.0]}
    reporter.test_started("Granite", "Full-GPU", "prompt")
    reporter.progress("llama-bench: benchmark 9/12: depth run 1/10", None)
    sample = {
        "cpu_percent": 26,
        "gpus": [
            {
                "util_gpu_percent": 96,
                "memory_used_bytes": 11 * 1024**3,
                "memory_total_bytes": 12 * 1024**3,
                "power_w": 50,
                "temperature_c": 45,
            }
        ],
    }
    line = reporter.status_line(sample)
    assert len(line) <= 60
    assert "noch ca." in line and "[6/18]" in line


def test_status_line_uses_ascii_when_the_stream_cannot_encode_blocks():
    class Latin(FakeTty):
        encoding = "ascii"

    reporter = LiveReporter(Latin())
    reporter._width = lambda: 100  # type: ignore[method-assign]
    reporter.run_started("SRV", 4)
    reporter.test_started("M", "P", "prompt")
    line = reporter.status_line()
    assert "█" not in line and "#" not in line.replace("#", "") and "---" in line


def test_overall_fraction_is_zero_without_tests_and_bounded():
    reporter = _live(total=0)
    assert reporter.overall_fraction() == 0.0
    reporter = _live(total=2)
    reporter.finished_tests = 2
    reporter._phase_fraction = 1.0
    assert reporter.overall_fraction() == 1.0


def test_progress_is_rate_limited_and_abort_clears_the_line():
    stream = FakeTty()
    reporter = LiveReporter(stream)
    reporter.run_started("SRV", 3)
    reporter.test_started("M", "P", "prompt")
    assert reporter._line_length > 0
    reporter.abort()
    assert reporter._line_length == 0
    assert stream.getvalue().endswith("\r")
    reporter.abort()  # zweites Mal ohne Zeile: kein Fehler


def test_status_line_after_the_last_test_does_not_overflow_the_counter():
    reporter = _live(total=2)
    reporter.finished_tests = 2
    assert reporter.status_line().startswith("[2/2]")


# ------------------------------------------------------------ Restzeit (Plan)


def test_remaining_time_uses_each_open_tests_own_kind_when_a_plan_is_known():
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV", 4, ["prompt", "generation", "long_context", "long_context"])
    reporter._durations = {"prompt": [10.0], "generation": [20.0]}
    reporter.finished_tests = 2
    reporter._current_kind = "long_context"
    reporter._current_started = None
    # Aktueller Test (long_context) unbekannt -> Gesamtmittel 15; offen danach: ein weiterer long_context (15)
    assert reporter.remaining_seconds() == pytest.approx(30.0)
    reporter._durations["long_context"] = [100.0]
    reporter.finished_tests = 3
    assert reporter.remaining_seconds() == pytest.approx(100.0)


def test_remaining_time_ignores_a_plan_of_the_wrong_length():
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV", 4, ["prompt"])
    assert reporter._planned == []


def test_remaining_time_weights_recent_tests_of_a_kind_more():
    """Spaetere (groessere) Modelle sind langsamer: das juengste Ergebnis zaehlt staerker."""
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV", 4, ["gen"] * 4)
    reporter._durations = {"gen": [10.0, 40.0]}
    reporter.finished_tests = 2
    reporter._current_kind = "gen"
    reporter._current_started = None
    assert reporter._typical_duration([10.0, 40.0]) == pytest.approx(25.0)
    assert reporter.remaining_seconds() == pytest.approx(25.0 * 2)


def test_running_test_longer_than_average_adds_no_negative_remainder():
    reporter = Reporter(io.StringIO())
    reporter.run_started("SRV", 3, ["a", "a", "a"])
    reporter._durations = {"a": [10.0]}
    reporter.finished_tests = 1
    reporter._current_kind = "a"
    reporter._current_started = time.perf_counter() - 500
    assert reporter.remaining_seconds() == pytest.approx(10.0, abs=1.0)
