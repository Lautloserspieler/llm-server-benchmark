"""Token calibration: requested, locally counted and server-consumed prompt tokens.

Prompt sizes are either independently confirmed or reported as unverified; they
are never silently treated as ground truth. This module is pure computation plus
optional adapters. It adds **no** mandatory dependency and performs **no** online
lookup: a tokenizer is only used when the caller passes an adapter, and the
Hugging Face adapter loads a local ``tokenizer.json`` only.

State of a calibration record (``CALIBRATION_SCHEMA_VERSION`` 1):

* ``exact``      - a model-specific tokenizer counted the prompt and the server
                   consumed exactly that many tokens (plus an explicitly allowed
                   special-token overhead, which is recorded).
* ``truncated``  - the server consumed fewer tokens than the local count; the
                   prompt was cut and no size is claimed as verified.
* ``mismatch``   - the server consumed more tokens than allowed (for example a
                   chat template); no size is claimed as verified.
* ``unverified`` - not enough independent information; ``reason`` says why.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

CALIBRATION_SCHEMA_VERSION = 1

STATE_EXACT = "exact"
STATE_TRUNCATED = "truncated"
STATE_MISMATCH = "mismatch"
STATE_UNVERIFIED = "unverified"

# Reason codes (stable, machine-readable).
REASON_NO_TOKENIZER = "no_tokenizer"
REASON_TOKENIZER_UNAVAILABLE = "tokenizer_unavailable"
REASON_TOKENIZER_ERROR = "tokenizer_error"
REASON_MALFORMED_COUNT = "malformed_count"
REASON_INPUT_TOO_LARGE = "input_too_large"
REASON_NOT_MODEL_SPECIFIC = "tokenizer_not_model_specific"
REASON_NO_SERVER_COUNT = "no_server_count"
REASON_CONSUMED_BELOW_REQUESTED = "consumed_below_requested"
REASON_SERVER_TRUNCATED = "server_truncated"
REASON_COUNT_MISMATCH = "count_mismatch"
REASON_SPECIAL_OVERHEAD = "special_token_overhead"

# Guard against pathological inputs; tokenizers are not called on larger texts.
MAX_INPUT_CHARS = 8_000_000


class TokenizerError(Exception):
    """A tokenizer could not produce a trustworthy count; ``code`` is a reason code."""

    code = REASON_TOKENIZER_ERROR

    def __init__(self, message: str = "", code: str | None = None) -> None:
        super().__init__(message or (code or self.code))
        if code is not None:
            self.code = code


class TokenizerUnavailableError(TokenizerError):
    code = REASON_TOKENIZER_UNAVAILABLE


@runtime_checkable
class TokenizerAdapter(Protocol):
    """Counts tokens of a text. ``model_specific`` is True only if the count is
    that of the benchmarked model's own tokenizer."""

    name: str
    version: str
    model_specific: bool

    def count(self, text: str, add_special: bool = False) -> int:
        """Return the token count of ``text`` or raise :class:`TokenizerError`."""
        raise NotImplementedError


def checked_count(value: Any) -> int:
    """Return ``value`` as a token count or raise a typed ``malformed_count`` error."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TokenizerError(f"malformed token count: {value!r}", REASON_MALFORMED_COUNT)
    return value


# ------------------------------------------------------------------ adapters


@dataclass
class CallableTokenizer:
    """Wrap any ``str -> int`` function (tests, custom tokenizers)."""

    name: str
    version: str
    fn: Callable[[str], Any]
    model_specific: bool = True

    def count(self, text: str, add_special: bool = False) -> int:  # noqa: ARG002
        return checked_count(self.fn(text))


_REFERENCE_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class ReferenceTokenizer:
    """Deterministic word/punctuation counter for fixtures and tests.

    It is **not** any model's tokenizer, so records built with it can never reach
    the ``exact`` state.
    """

    name = "reference-regex"
    version = "1"
    model_specific = False

    def count(self, text: str, add_special: bool = False) -> int:  # noqa: ARG002
        return len(_REFERENCE_PATTERN.findall(text))


class HuggingFaceTokenizer:
    """Count with a local ``tokenizer.json`` via the optional ``tokenizers`` package.

    No download happens here; pass a file that already exists.
    """

    model_specific = True

    def __init__(self, tokenizer_file: str | Path, *, version: str | None = None) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise TokenizerUnavailableError(
                "optional package 'tokenizers' is not installed"
            ) from exc
        path = Path(tokenizer_file)
        if not path.is_file():
            raise TokenizerUnavailableError(f"tokenizer file not found: {path}")
        try:
            self._tokenizer = Tokenizer.from_file(str(path))
        except Exception as exc:
            raise TokenizerError(f"tokenizer file could not be loaded: {exc}") from exc
        self.name = f"tokenizers:{path.name}"
        self.version = version or _package_version("tokenizers")

    def count(self, text: str, add_special: bool = False) -> int:
        _guard_size(text)
        try:
            return checked_count(len(self._tokenizer.encode(text, add_special_tokens=add_special).ids))
        except TokenizerError:
            raise
        except Exception as exc:
            raise TokenizerError(str(exc)) from exc


class LlamaServerTokenizer:
    """Count with a running llama.cpp server's ``/tokenize`` endpoint.

    ``post`` is injectable (``post(url, json_payload) -> parsed_json``) so the
    adapter can be tested without a server. The default uses ``httpx``.
    """

    model_specific = True

    def __init__(
        self,
        base_url: str,
        *,
        post: Callable[[str, dict[str, Any]], Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 120.0,
        version: str = "server",
    ) -> None:
        self._url = base_url.rstrip("/") + "/tokenize"
        self._post = post or self._httpx_post
        self._headers = headers or {}
        self._timeout = timeout
        self.name = "llama.cpp:/tokenize"
        self.version = version

    def _httpx_post(self, url: str, payload: dict[str, Any]) -> Any:
        import httpx

        response = httpx.post(url, json=payload, headers=self._headers, timeout=self._timeout)
        response.raise_for_status()
        return response.json()

    def count(self, text: str, add_special: bool = False) -> int:
        _guard_size(text)
        try:
            data = self._post(self._url, {"content": text, "add_special": add_special})
        except Exception as exc:
            raise TokenizerError(f"/tokenize failed: {exc}") from exc
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, list):
            raise TokenizerError("/tokenize response has no token list", REASON_MALFORMED_COUNT)
        return len(tokens)


def _guard_size(text: str) -> None:
    if len(text) > MAX_INPUT_CHARS:
        raise TokenizerError(f"input exceeds {MAX_INPUT_CHARS} characters", REASON_INPUT_TOO_LARGE)


def _package_version(package: str) -> str:
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:
        return "unknown"


def resolve_tokenizer_from_config(
    cfg: dict[str, Any],
    *,
    base_url: str | None = None,
    api_style: str | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[TokenizerAdapter | None, str | None]:
    """Resolve an optional local or llama.cpp-server tokenizer from config.

    Returns ``(adapter, error_reason)``. Never downloads anything and never
    raises when a configured tokenizer is unavailable.
    """
    raw_path = cfg.get("tokenizer_path")
    if not raw_path:
        return None, None
    spec = str(raw_path).strip()
    if not spec:
        return None, None
    if spec.lower() in {"server", "llama_server", "/tokenize"}:
        if not base_url or (api_style and api_style not in {"llama_cpp", "llama_cpp_chat"}):
            return None, REASON_TOKENIZER_UNAVAILABLE
        return LlamaServerTokenizer(base_url, headers=headers), None

    path = Path(spec)
    if not path.is_absolute() and cfg.get("_config_dir"):
        path = Path(str(cfg["_config_dir"])) / path
    try:
        return HuggingFaceTokenizer(path), None
    except TokenizerError as exc:
        return None, exc.code


# ------------------------------------------------------------------- records


def calibration_record(
    *,
    requested_tokens: int | None,
    consumed_tokens: Any,
    text: str | None = None,
    tokenizer: TokenizerAdapter | None = None,
    allowed_overhead: int = 0,
    add_special: bool = False,
) -> dict[str, Any]:
    """Build the record that stores requested, local and consumed counts separately.

    ``consumed_tokens`` is what the server reported (for example
    ``usage.prompt_tokens``). ``allowed_overhead`` is the number of extra tokens a
    server legitimately adds (for example a BOS token); it is recorded when used.
    """
    reason: str | None = None

    requested: int | None = None
    if requested_tokens is not None:
        try:
            requested = checked_count(requested_tokens)
        except TokenizerError:
            reason = REASON_MALFORMED_COUNT

    consumed: int | None = None
    if consumed_tokens is not None:
        try:
            consumed = checked_count(consumed_tokens)
        except TokenizerError:
            reason = reason or REASON_MALFORMED_COUNT

    overhead = checked_count(allowed_overhead)

    local: int | None = None
    local_reason: str | None = None
    if tokenizer is None or text is None:
        local_reason = REASON_NO_TOKENIZER
    else:
        try:
            local = tokenizer.count(text, add_special)
        except TokenizerError as exc:
            local_reason = exc.code
        except Exception:
            local_reason = REASON_TOKENIZER_ERROR

    state, state_reason = _decide(requested, local, consumed, tokenizer, overhead, local_reason)
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "requested_tokens": requested,
        "local_tokens": local,
        "consumed_tokens": consumed,
        "allowed_overhead": overhead,
        "target_delta": (consumed - requested) if consumed is not None and requested is not None else None,
        "tokenizer": (
            {"name": tokenizer.name, "version": tokenizer.version, "model_specific": tokenizer.model_specific}
            if tokenizer is not None
            else None
        ),
        "state": state,
        "reason": reason or state_reason,
    }


def _decide(
    requested: int | None,
    local: int | None,
    consumed: int | None,
    tokenizer: TokenizerAdapter | None,
    overhead: int,
    local_reason: str | None,
) -> tuple[str, str | None]:
    if consumed is None:
        return STATE_UNVERIFIED, REASON_NO_SERVER_COUNT
    if local is None or tokenizer is None:
        if requested is not None and consumed < requested:
            # Possible truncation, but without a local count it cannot be proven.
            return STATE_UNVERIFIED, REASON_CONSUMED_BELOW_REQUESTED
        return STATE_UNVERIFIED, local_reason or REASON_NO_TOKENIZER
    if not tokenizer.model_specific:
        return STATE_UNVERIFIED, REASON_NOT_MODEL_SPECIFIC
    if consumed < local:
        return STATE_TRUNCATED, REASON_SERVER_TRUNCATED
    if consumed == local:
        return STATE_EXACT, None
    if consumed <= local + overhead:
        return STATE_EXACT, REASON_SPECIAL_OVERHEAD
    return STATE_MISMATCH, REASON_COUNT_MISMATCH


def is_verified(record: dict[str, Any]) -> bool:
    """True only for records whose prompt size was independently confirmed."""
    return record.get("state") == STATE_EXACT


# ------------------------------------------------------------------ fixtures

# Deterministic inputs; counts depend on the tokenizer, so none are hard-coded.
FIXTURE_UNITS: dict[str, tuple[str, ...]] = {
    "english": ("The", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog."),
    "german": ("Der", "schnelle", "braune", "Fuchs", "springt", "ueber", "den", "faulen", "Hund."),
    "code": ("def", "add(a,", "b):", "return", "a", "+", "b", "#", "sum"),
    "multilingual": ("Hello", "世界", "Привет", "مرحبا", "こんにちは", "नमस्ते", "café", "naïve"),
    "special": ("<s>", "</s>", "<|endoftext|>", "<|im_start|>", "<unk>", "[INST]", "[/INST]"),
}
FIXTURE_KINDS = tuple(FIXTURE_UNITS)


def fixture_text(kind: str, words: int) -> str:
    """Deterministic text of ``words`` repeated unit words of the fixture ``kind``."""
    try:
        units = FIXTURE_UNITS[kind]
    except KeyError:
        raise ValueError(f"unknown fixture kind: {kind!r} (known: {', '.join(FIXTURE_KINDS)})") from None
    if words < 0:
        raise ValueError("words must be non-negative")
    return " ".join(units[i % len(units)] for i in range(words))


def fit_text_to_tokens(
    tokenizer: TokenizerAdapter,
    target_tokens: int,
    kind: str = "english",
    *,
    add_special: bool = False,
) -> dict[str, Any]:
    """Build a fixture text whose local token count is as close as possible to the target.

    The count is the tokenizer's, so ``exact`` here means "this tokenizer counts
    exactly ``target_tokens``" - the server-side check is separate
    (:func:`calibration_record`). Never exceeds the target when it cannot hit it.
    """
    target = checked_count(target_tokens)
    if target == 0:
        return {"text": "", "tokens": 0, "exact": True, "kind": kind}

    def count(words: int) -> int:
        return tokenizer.count(fixture_text(kind, words), add_special)

    low, high = 1, 1
    while count(high) < target:
        low, high = high, high * 2
        if high > MAX_INPUT_CHARS // 4:
            raise TokenizerError("target is too large for the fixture search", REASON_INPUT_TOO_LARGE)
    # smallest word count whose token count is >= target
    while low < high:
        mid = (low + high) // 2
        if count(mid) >= target:
            high = mid
        else:
            low = mid + 1
    words = low
    tokens = count(words)
    if tokens > target:
        # Overshot (multi-token words): step back to the largest count not above the target.
        while words > 0 and tokens > target:
            words -= 1
            tokens = count(words)
    return {
        "text": fixture_text(kind, words),
        "tokens": tokens,
        "exact": tokens == target,
        "kind": kind,
    }


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate states over repetitions; one non-exact record makes the run unverified."""
    counts: dict[str, int] = {}
    for record in records:
        state = str(record.get("state", STATE_UNVERIFIED))
        counts[state] = counts.get(state, 0) + 1
    verified = bool(records) and counts.get(STATE_EXACT, 0) == len(records)
    return {"records": len(records), "states": counts, "verified": verified}


def dump_record(record: dict[str, Any]) -> str:
    """Stable JSON for fixtures and golden files."""
    return json.dumps(record, sort_keys=True, ensure_ascii=False)
