"""Request-level latency, SLO compliance and Goodput.

Pure computation on per-request timestamp traces; no network, no GPU. All
timestamps are seconds on one monotonic clock. A metric that cannot be derived
honestly is ``None`` and the reason is recorded in ``unavailable`` - missing data
is never replaced by zero.

Definitions (``REQUEST_METRICS_SCHEMA_VERSION`` 1):

* TTFT  = ``first_token_at - sent_at``; needs at least one output token.
* E2E   = ``completed_at - sent_at``.
* ITL   = differences of consecutive ``token_times`` (only when provided).
* TPOT  = ``(last_token_at - first_token_at) / (output_tokens - 1)``; needs at
  least two output tokens.
* A request is *compliant* when it succeeded, was not aborted and every
  configured SLO threshold is met (``<=``). If a configured threshold cannot be
  checked because its metric is unavailable, the request is *unverifiable*, not
  compliant. Unverifiable requests are reported separately.
* Request Goodput = compliant requests / measurement window.
  Token Goodput   = output tokens of compliant requests / measurement window.
  Total throughput is reported alongside: output tokens of all successful
  measured requests / measurement window.
* Retries share a ``request_id``; only the highest ``attempt`` counts as the
  outcome of that request, earlier attempts are only counted as retries.
  Warmup requests are excluded from every figure except ``warmup_excluded``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

REQUEST_METRICS_SCHEMA_VERSION = 1

# Example profile from the roadmap; thresholds are always configured per workload.
DEFAULT_SLO_EXAMPLE: dict[str, float] = {
    "ttft_s_max": 1.0,
    "tpot_s_max": 0.1,
    "e2e_s_max": 15.0,
    "success_rate_min": 0.99,
}

_TIMESTAMP_ORDER = ("sent_at", "first_byte_at", "first_token_at", "last_token_at", "completed_at")


@dataclass(frozen=True)
class RequestTrace:
    """Timestamps and outcome of one request attempt."""

    request_id: str
    scheduled_at: float | None = None
    sent_at: float | None = None
    first_byte_at: float | None = None
    first_token_at: float | None = None
    last_token_at: float | None = None
    completed_at: float | None = None
    error_at: float | None = None
    output_tokens: int | None = None
    token_times: tuple[float, ...] | None = None
    success: bool = True
    aborted: bool = False
    attempt: int = 1
    warmup: bool = False


@dataclass(frozen=True)
class SloProfile:
    """Per-workload SLO thresholds; ``None`` means the criterion is not configured."""

    ttft_s_max: float | None = None
    tpot_s_max: float | None = None
    e2e_s_max: float | None = None
    success_rate_min: float | None = None

    def __post_init__(self) -> None:
        for name in ("ttft_s_max", "tpot_s_max", "e2e_s_max"):
            value = getattr(self, name)
            if value is None:
                continue
            if not _is_number(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        rate = self.success_rate_min
        if rate is not None and (not _is_number(rate) or not 0.0 <= rate <= 1.0):
            raise ValueError("success_rate_min must be between 0 and 1")

    def as_dict(self) -> dict[str, float | None]:
        return {
            "ttft_s_max": self.ttft_s_max,
            "tpot_s_max": self.tpot_s_max,
            "e2e_s_max": self.e2e_s_max,
            "success_rate_min": self.success_rate_min,
        }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolated percentile, ``p`` in [0, 1]; ``None`` for no data."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p
    lower = math.floor(k)
    upper = math.ceil(k)
    if lower == upper:
        return xs[int(k)]
    return xs[lower] * (upper - k) + xs[upper] * (k - lower)


def _timestamps_ordered(trace: RequestTrace) -> bool:
    present = [getattr(trace, name) for name in _TIMESTAMP_ORDER if getattr(trace, name) is not None]
    if not all(_is_number(value) for value in present):
        return False
    return all(a <= b for a, b in zip(present, present[1:], strict=False))


def request_metrics(trace: RequestTrace) -> dict[str, Any]:
    """Latency metrics of a single attempt, with reasons for unavailable ones."""
    metrics: dict[str, Any] = {"ttft_s": None, "tpot_s": None, "e2e_s": None, "itl_s": None}
    unavailable: dict[str, str] = {}

    if not _timestamps_ordered(trace):
        reason = "timestamps_invalid"
        unavailable.update({"ttft_s": reason, "tpot_s": reason, "e2e_s": reason, "itl_s": reason})
        return {**metrics, "unavailable": unavailable}

    raw_tokens = trace.output_tokens
    tokens: int | None = raw_tokens if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) else None

    if trace.sent_at is None:
        unavailable["ttft_s"] = unavailable["e2e_s"] = "sent_at_missing"
    else:
        if trace.completed_at is None:
            unavailable["e2e_s"] = "completed_at_missing"
        else:
            metrics["e2e_s"] = trace.completed_at - trace.sent_at
        if tokens == 0:
            unavailable["ttft_s"] = "no_output_tokens"
        elif trace.first_token_at is None:
            unavailable["ttft_s"] = "first_token_at_missing"
        else:
            metrics["ttft_s"] = trace.first_token_at - trace.sent_at

    if tokens == 0:
        unavailable["tpot_s"] = "no_output_tokens"
    elif tokens is None:
        unavailable["tpot_s"] = "output_tokens_missing"
    elif tokens < 2:
        unavailable["tpot_s"] = "fewer_than_two_tokens"
    elif trace.first_token_at is None or trace.last_token_at is None:
        unavailable["tpot_s"] = "token_timestamps_missing"
    else:
        metrics["tpot_s"] = (trace.last_token_at - trace.first_token_at) / (tokens - 1)

    times = trace.token_times
    if times is None:
        unavailable["itl_s"] = "token_times_missing"
    elif len(times) < 2:
        unavailable["itl_s"] = "fewer_than_two_tokens"
    elif not all(_is_number(t) for t in times) or any(b < a for a, b in zip(times, times[1:], strict=False)):
        unavailable["itl_s"] = "timestamps_invalid"
    else:
        metrics["itl_s"] = [b - a for a, b in zip(times, times[1:], strict=False)]

    return {**metrics, "unavailable": unavailable}


_CHECKS = (("ttft_s", "ttft_s_max"), ("tpot_s", "tpot_s_max"), ("e2e_s", "e2e_s_max"))


def evaluate_request(trace: RequestTrace, slo: SloProfile) -> str:
    """Return ``"pass"``, ``"fail"`` or ``"unverifiable"`` for one final attempt."""
    if not trace.success or trace.aborted:
        return "fail"
    metrics = request_metrics(trace)
    verdict = "pass"
    for metric_name, limit_name in _CHECKS:
        limit = getattr(slo, limit_name)
        if limit is None:
            continue
        value = metrics[metric_name]
        if value is None:
            verdict = "unverifiable"
        elif value > limit:
            return "fail"
    return verdict


def _final_attempts(traces: Iterable[RequestTrace]) -> tuple[list[RequestTrace], int]:
    latest: dict[str, RequestTrace] = {}
    retries = 0
    for trace in traces:
        current = latest.get(trace.request_id)
        if current is None:
            latest[trace.request_id] = trace
        else:
            retries += 1
            if trace.attempt > current.attempt:
                latest[trace.request_id] = trace
    return list(latest.values()), retries


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "mean": (sum(values) / len(values)) if values else None,
    }


def summarize(
    traces: Iterable[RequestTrace],
    slo: SloProfile,
    window_s: float | None,
) -> dict[str, Any]:
    """Aggregate request traces into latency distributions, SLO result and Goodput.

    ``window_s`` is the measurement duration used as the denominator of all rates.
    Without a positive window the rates are ``None`` (reported as unavailable).
    """
    all_traces = list(traces)
    warmup = [t for t in all_traces if t.warmup]
    measured, retries = _final_attempts(t for t in all_traces if not t.warmup)

    window_ok = _is_number(window_s) and window_s is not None and window_s > 0
    total = len(measured)
    succeeded = [t for t in measured if t.success and not t.aborted]
    aborted = sum(1 for t in measured if t.aborted)

    ttfts: list[float] = []
    tpots: list[float] = []
    e2es: list[float] = []
    for trace in succeeded:
        metrics = request_metrics(trace)
        for key, bucket in (("ttft_s", ttfts), ("tpot_s", tpots), ("e2e_s", e2es)):
            if metrics[key] is not None:
                bucket.append(metrics[key])

    verdicts = [evaluate_request(t, slo) for t in measured]
    compliant = [t for t, v in zip(measured, verdicts, strict=True) if v == "pass"]
    unverifiable = sum(1 for v in verdicts if v == "unverifiable")
    failed = sum(1 for v in verdicts if v == "fail")

    success_rate = (len(succeeded) / total) if total else None
    if slo.success_rate_min is None:
        success_ok: bool | None = None
    elif success_rate is None:
        success_ok = None
    else:
        success_ok = success_rate >= slo.success_rate_min

    def _tokens(items: Iterable[RequestTrace]) -> int | None:
        counts = [t.output_tokens for t in items]
        if any(c is None or isinstance(c, bool) for c in counts):
            return None
        return sum(c for c in counts if c is not None)

    succeeded_tokens = _tokens(succeeded)
    compliant_tokens = _tokens(compliant)

    def _rate(amount: float | int | None) -> float | None:
        if not window_ok or amount is None or window_s is None:
            return None
        return amount / window_s

    return {
        "schema_version": REQUEST_METRICS_SCHEMA_VERSION,
        "slo": slo.as_dict(),
        "window_s": float(window_s) if window_ok and window_s is not None else None,
        "requests": {
            "measured": total,
            "succeeded": len(succeeded),
            "failed": total - len(succeeded),
            "aborted": aborted,
            "retries": retries,
            "warmup_excluded": len(warmup),
            "slo_pass": len(compliant),
            "slo_fail": failed,
            "slo_unverifiable": unverifiable,
        },
        "success_rate": success_rate,
        "success_rate_ok": success_ok,
        "latency": {
            "ttft_s": _distribution(ttfts),
            "tpot_s": _distribution(tpots),
            "e2e_s": _distribution(e2es),
        },
        "throughput": {
            "total_output_tokens_per_s": _rate(succeeded_tokens),
            "total_requests_per_s": _rate(len(succeeded)),
        },
        "goodput": {
            "requests_per_s": _rate(len(compliant)),
            "output_tokens_per_s": _rate(compliant_tokens),
            "denominator": "measurement_window_s",
        },
        "unavailable": _summary_unavailable(window_ok, succeeded_tokens, compliant_tokens, total),
    }


def _summary_unavailable(
    window_ok: bool, succeeded_tokens: int | None, compliant_tokens: int | None, total: int
) -> dict[str, str]:
    reasons: dict[str, str] = {}
    if not window_ok:
        reasons["rates"] = "window_missing_or_invalid"
    if total == 0:
        reasons["requests"] = "no_measured_requests"
    if succeeded_tokens is None:
        reasons["total_output_tokens_per_s"] = "output_tokens_missing"
    if compliant_tokens is None:
        reasons["goodput_output_tokens_per_s"] = "output_tokens_missing"
    return reasons
