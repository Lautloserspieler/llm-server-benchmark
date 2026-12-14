"""Reference-value tests for request-level latency, SLO compliance and Goodput.

All expected numbers below are computed by hand from the timestamps, not by the
code under test.
"""
import math

import pytest

from llmbench.endpoint import percentile as endpoint_percentile
from llmbench.request_metrics import (
    DEFAULT_SLO_EXAMPLE,
    REQUEST_METRICS_SCHEMA_VERSION,
    RequestTrace,
    SloProfile,
    evaluate_request,
    percentile,
    request_metrics,
    summarize,
)


def trace(request_id="r", sent=0.0, first=0.5, last=1.5, done=1.6, tokens=11, **kw):
    return RequestTrace(
        request_id=request_id,
        sent_at=sent,
        first_token_at=first,
        last_token_at=last,
        completed_at=done,
        output_tokens=tokens,
        **kw,
    )


# --- single request -------------------------------------------------------


def test_ttft_tpot_e2e_reference_values():
    m = request_metrics(trace(sent=10.0, first=10.5, last=11.5, done=11.6, tokens=11))
    assert m["ttft_s"] == pytest.approx(0.5)
    assert m["e2e_s"] == pytest.approx(1.6)
    # (11.5 - 10.5) / (11 - 1) = 0.1
    assert m["tpot_s"] == pytest.approx(0.1)
    assert m["unavailable"]["itl_s"] == "token_times_missing"


def test_itl_from_token_times():
    m = request_metrics(trace(token_times=(0.5, 0.6, 0.8, 1.1)))
    assert m["itl_s"] == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.parametrize(
    "times, reason",
    [((0.5,), "fewer_than_two_tokens"), ((0.5, 0.4), "timestamps_invalid"), ((0.5, float("nan")), "timestamps_invalid")],
)
def test_itl_unavailable_reasons(times, reason):
    m = request_metrics(trace(token_times=times))
    assert m["itl_s"] is None
    assert m["unavailable"]["itl_s"] == reason


def test_zero_token_output_has_no_ttft_or_tpot_but_keeps_e2e():
    m = request_metrics(trace(first=None, last=None, tokens=0))
    assert m["ttft_s"] is None and m["tpot_s"] is None
    assert m["e2e_s"] == pytest.approx(1.6)
    assert m["unavailable"]["ttft_s"] == "no_output_tokens"
    assert m["unavailable"]["tpot_s"] == "no_output_tokens"


def test_single_token_has_ttft_but_no_tpot():
    m = request_metrics(trace(first=0.4, last=0.4, tokens=1))
    assert m["ttft_s"] == pytest.approx(0.4)
    assert m["tpot_s"] is None
    assert m["unavailable"]["tpot_s"] == "fewer_than_two_tokens"


def test_missing_timestamps_are_unavailable_not_zero():
    m = request_metrics(RequestTrace(request_id="x", output_tokens=5))
    assert m["ttft_s"] is None and m["e2e_s"] is None
    assert m["unavailable"]["ttft_s"] == "sent_at_missing"
    assert m["unavailable"]["tpot_s"] == "token_timestamps_missing"

    m = request_metrics(RequestTrace(request_id="x", sent_at=0.0, output_tokens=5))
    assert m["unavailable"]["e2e_s"] == "completed_at_missing"
    assert m["unavailable"]["ttft_s"] == "first_token_at_missing"


def test_missing_output_token_count_makes_tpot_unavailable():
    m = request_metrics(trace(tokens=None))
    assert m["tpot_s"] is None
    assert m["unavailable"]["tpot_s"] == "output_tokens_missing"
    assert m["ttft_s"] == pytest.approx(0.5)


def test_out_of_order_or_non_numeric_timestamps_are_rejected():
    m = request_metrics(trace(first=2.0, last=1.5))
    assert m["ttft_s"] is None and m["e2e_s"] is None
    assert set(m["unavailable"].values()) == {"timestamps_invalid"}
    m = request_metrics(trace(first=float("inf"), last=float("inf")))
    assert m["unavailable"]["ttft_s"] == "timestamps_invalid"


# --- percentiles ----------------------------------------------------------


def test_percentile_reference_values():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(data, 0.50) == 3.0
    assert percentile(data, 0.95) == pytest.approx(4.8)  # 4 + 0.8 * (5 - 4)
    assert percentile(data, 0.99) == pytest.approx(4.96)
    assert percentile([7.0], 0.95) == 7.0
    assert percentile([], 0.5) is None


def test_percentile_matches_existing_endpoint_definition():
    data = [0.3, 0.1, 0.9, 0.5, 0.7, 2.0]
    for p in (0.0, 0.5, 0.95, 0.99, 1.0):
        assert percentile(data, p) == pytest.approx(endpoint_percentile(data, p))


# --- SLO verdicts, exact boundaries ---------------------------------------


@pytest.mark.parametrize(
    "ttft, verdict",
    [(0.9999, "pass"), (1.0, "pass"), (1.0001, "fail")],
)
def test_ttft_boundary(ttft, verdict):
    t = trace(first=ttft, last=ttft + 1.0, done=ttft + 1.1)
    assert evaluate_request(t, SloProfile(ttft_s_max=1.0)) == verdict


@pytest.mark.parametrize("e2e, verdict", [(14.999, "pass"), (15.0, "pass"), (15.001, "fail")])
def test_e2e_boundary(e2e, verdict):
    t = trace(first=0.5, last=e2e - 0.1, done=e2e)
    assert evaluate_request(t, SloProfile(e2e_s_max=15.0)) == verdict


def test_tpot_boundary():
    # 11 tokens, last - first = 1.0 s -> TPOT 0.1 s exactly
    assert evaluate_request(trace(), SloProfile(tpot_s_max=0.1)) == "pass"
    assert evaluate_request(trace(), SloProfile(tpot_s_max=0.0999)) == "fail"


def test_combined_slo_requires_every_threshold():
    slo = SloProfile(ttft_s_max=1.0, tpot_s_max=0.1, e2e_s_max=15.0)
    assert evaluate_request(trace(), slo) == "pass"
    assert evaluate_request(trace(first=1.2, last=2.2, done=2.3), slo) == "fail"  # TTFT too slow
    assert evaluate_request(trace(last=2.5, done=2.6), slo) == "fail"  # TPOT 0.2
    assert evaluate_request(trace(done=16.0, last=15.9), slo) == "fail"  # E2E and TPOT


def test_failed_or_aborted_requests_never_pass():
    slo = SloProfile(ttft_s_max=10.0)
    assert evaluate_request(trace(success=False), slo) == "fail"
    assert evaluate_request(trace(aborted=True), slo) == "fail"


def test_unverifiable_when_a_configured_metric_is_missing():
    slo = SloProfile(ttft_s_max=1.0, tpot_s_max=0.1)
    zero_tokens = trace(first=None, last=None, tokens=0)
    assert evaluate_request(zero_tokens, slo) == "unverifiable"
    # an unconfigured missing metric does not matter
    assert evaluate_request(zero_tokens, SloProfile(e2e_s_max=5.0)) == "pass"
    # a verifiable violation wins over an unverifiable criterion
    slow = trace(first=None, last=None, tokens=0, done=20.0)
    assert evaluate_request(slow, SloProfile(ttft_s_max=1.0, e2e_s_max=15.0)) == "fail"


def test_slo_profile_validation():
    with pytest.raises(ValueError):
        SloProfile(ttft_s_max=-1.0)
    with pytest.raises(ValueError):
        SloProfile(e2e_s_max="fast")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SloProfile(success_rate_min=1.5)
    with pytest.raises(ValueError):
        SloProfile(success_rate_min=True)  # type: ignore[arg-type]
    assert SloProfile(**DEFAULT_SLO_EXAMPLE).as_dict() == DEFAULT_SLO_EXAMPLE


# --- aggregation: known mixed fixture -------------------------------------


def mixed_fixture():
    """10 requests over a 10 s window; every expected number is derived by hand.

    r1  pass, 100 tokens          r6  fail, TTFT 1.5 s, 50 tokens (success)
    r2  pass, 100 tokens          r7  failed request (error), no tokens
    r3  pass, 50 tokens           r8  aborted
    r4  pass, 50 tokens           r9  zero tokens, success -> unverifiable (TTFT)
    r5  pass, 200 tokens          r10 warmup -> excluded
    """

    def ok(rid, tokens, ttft=0.5):
        # TPOT fixed at 0.05 s, E2E well below 15 s
        span = 0.05 * (tokens - 1)
        return RequestTrace(
            request_id=rid, sent_at=0.0, first_token_at=ttft, last_token_at=ttft + span,
            completed_at=ttft + span + 0.1, output_tokens=tokens,
        )

    return [
        ok("r1", 100), ok("r2", 100), ok("r3", 50), ok("r4", 50), ok("r5", 200),
        ok("r6", 50, ttft=1.5),
        RequestTrace(request_id="r7", sent_at=0.0, error_at=0.2, success=False, output_tokens=0),
        RequestTrace(request_id="r8", sent_at=0.0, success=False, aborted=True),
        RequestTrace(request_id="r9", sent_at=0.0, completed_at=0.3, output_tokens=0),
        RequestTrace(request_id="r10", warmup=True, sent_at=0.0, first_token_at=0.1, last_token_at=0.2,
                     completed_at=0.3, output_tokens=999),
    ]


def test_goodput_reference_values_and_denominators():
    slo = SloProfile(ttft_s_max=1.0, tpot_s_max=0.1, e2e_s_max=15.0, success_rate_min=0.99)
    s = summarize(mixed_fixture(), slo, window_s=10.0)

    assert s["schema_version"] == REQUEST_METRICS_SCHEMA_VERSION
    assert s["requests"] == {
        "measured": 9, "succeeded": 7, "failed": 2, "aborted": 1, "retries": 0,
        "warmup_excluded": 1, "slo_pass": 5, "slo_fail": 3, "slo_unverifiable": 1,
    }
    # 5 compliant requests (r1-r5) / 10 s
    assert s["goodput"]["requests_per_s"] == pytest.approx(0.5)
    # (100 + 100 + 50 + 50 + 200) tokens / 10 s
    assert s["goodput"]["output_tokens_per_s"] == pytest.approx(50.0)
    # total throughput keeps r6 and the zero-token request: (500 + 50) tokens / 10 s
    assert s["throughput"]["total_output_tokens_per_s"] == pytest.approx(55.0)
    assert s["throughput"]["total_requests_per_s"] == pytest.approx(0.7)
    # run-level success 7/9 < 99 %
    assert s["success_rate"] == pytest.approx(7 / 9)
    assert s["success_rate_ok"] is False
    # warmup tokens (999) are not in any figure
    assert s["goodput"]["denominator"] == "measurement_window_s"


def test_latency_distribution_excludes_failures_and_warmup():
    slo = SloProfile(ttft_s_max=1.0)
    s = summarize(mixed_fixture(), slo, window_s=10.0)
    ttft = s["latency"]["ttft_s"]
    # r1-r6 only: five values of 0.5 and one of 1.5 (r9 has no tokens, r7/r8 failed)
    assert ttft["count"] == 6
    assert ttft["p50"] == pytest.approx(0.5)
    assert ttft["p95"] == pytest.approx(0.5 + 0.75 * 1.0)  # rank 4.75 between 0.5 and 1.5
    assert ttft["mean"] == pytest.approx((5 * 0.5 + 1.5) / 6)
    assert s["latency"]["tpot_s"]["p50"] == pytest.approx(0.05)
    assert s["latency"]["e2e_s"]["count"] == 7  # r9 has an E2E, zero tokens notwithstanding


# --- retries, windows, unavailable ----------------------------------------


def test_retries_count_once_and_use_the_last_attempt():
    first_try = RequestTrace(request_id="a", attempt=1, sent_at=0.0, error_at=0.1, success=False, output_tokens=0)
    second_try = trace(request_id="a", attempt=2)
    # order of arrival must not matter
    for traces in ([first_try, second_try], [second_try, first_try]):
        s = summarize(traces, SloProfile(e2e_s_max=15.0), window_s=2.0)
        assert s["requests"]["measured"] == 1
        assert s["requests"]["retries"] == 1
        assert s["requests"]["succeeded"] == 1
        assert s["goodput"]["requests_per_s"] == pytest.approx(0.5)


@pytest.mark.parametrize("window", [None, 0, -1.0, float("nan"), True])
def test_invalid_window_makes_all_rates_unavailable(window):
    s = summarize([trace()], SloProfile(e2e_s_max=15.0), window_s=window)  # type: ignore[arg-type]
    assert s["window_s"] is None
    assert s["goodput"]["requests_per_s"] is None
    assert s["goodput"]["output_tokens_per_s"] is None
    assert s["throughput"]["total_output_tokens_per_s"] is None
    assert s["unavailable"]["rates"] == "window_missing_or_invalid"
    assert s["requests"]["slo_pass"] == 1  # counts are still exact


def test_missing_token_counts_make_token_rates_unavailable_but_not_request_rates():
    s = summarize([trace(tokens=None)], SloProfile(e2e_s_max=15.0), window_s=1.0)
    assert s["goodput"]["requests_per_s"] == pytest.approx(1.0)
    assert s["goodput"]["output_tokens_per_s"] is None
    assert s["throughput"]["total_output_tokens_per_s"] is None
    assert s["unavailable"]["goodput_output_tokens_per_s"] == "output_tokens_missing"


def test_empty_input_is_reported_not_faked():
    s = summarize([], SloProfile(success_rate_min=0.99), window_s=5.0)
    assert s["requests"]["measured"] == 0
    assert s["success_rate"] is None and s["success_rate_ok"] is None
    assert s["goodput"]["requests_per_s"] == 0.0
    assert s["latency"]["ttft_s"]["p50"] is None
    assert s["unavailable"]["requests"] == "no_measured_requests"


def test_success_rate_not_evaluated_without_threshold():
    s = summarize(mixed_fixture(), SloProfile(ttft_s_max=1.0), window_s=10.0)
    assert s["success_rate_ok"] is None


def test_summary_is_json_serializable():
    import json

    s = summarize(mixed_fixture(), SloProfile(**DEFAULT_SLO_EXAMPLE), window_s=10.0)
    assert not any(isinstance(v, float) and math.isnan(v) for v in json.loads(json.dumps(s))["goodput"].values()
                   if v is not None)
