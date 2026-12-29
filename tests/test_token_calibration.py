"""Tests for token calibration: exact, truncated, mismatch and unverified records."""
import json
import sys
import types

import pytest

from llmbench import token_calibration as tc
from llmbench.token_calibration import (
    CallableTokenizer,
    HuggingFaceTokenizer,
    LlamaServerTokenizer,
    ReferenceTokenizer,
    TokenizerError,
    TokenizerUnavailableError,
    calibration_record,
    checked_count,
    fit_text_to_tokens,
    fixture_text,
    is_verified,
    summarize_records,
)


def word_tokenizer(model_specific=True):
    """One token per whitespace-separated word: a trivially exact reference."""
    return CallableTokenizer("words", "1", lambda text: len(text.split()), model_specific=model_specific)


TEXT = "alpha beta gamma delta epsilon"  # 5 tokens for word_tokenizer


# --- record states --------------------------------------------------------


def test_exact_when_server_consumed_equals_local_count():
    rec = calibration_record(requested_tokens=5, consumed_tokens=5, text=TEXT, tokenizer=word_tokenizer())
    assert (rec["state"], rec["reason"]) == ("exact", None)
    assert rec["requested_tokens"] == 5 and rec["local_tokens"] == 5 and rec["consumed_tokens"] == 5
    assert rec["target_delta"] == 0
    assert rec["tokenizer"] == {"name": "words", "version": "1", "model_specific": True}
    assert is_verified(rec)


def test_counts_are_stored_separately_even_when_they_differ():
    rec = calibration_record(requested_tokens=4096, consumed_tokens=5, text=TEXT, tokenizer=word_tokenizer())
    assert rec["state"] == "exact"  # server agrees with the local count...
    assert rec["target_delta"] == 5 - 4096  # ...but the target was missed and that is visible


def test_truncation_is_detected_and_never_verified():
    rec = calibration_record(requested_tokens=5, consumed_tokens=3, text=TEXT, tokenizer=word_tokenizer())
    assert (rec["state"], rec["reason"]) == ("truncated", "server_truncated")
    assert not is_verified(rec)


def test_extra_server_tokens_are_a_mismatch_unless_overhead_is_allowed():
    rec = calibration_record(requested_tokens=5, consumed_tokens=6, text=TEXT, tokenizer=word_tokenizer())
    assert (rec["state"], rec["reason"]) == ("mismatch", "count_mismatch")
    allowed = calibration_record(
        requested_tokens=5, consumed_tokens=6, text=TEXT, tokenizer=word_tokenizer(), allowed_overhead=1
    )
    assert (allowed["state"], allowed["reason"]) == ("exact", "special_token_overhead")
    assert allowed["allowed_overhead"] == 1
    over = calibration_record(
        requested_tokens=5, consumed_tokens=8, text=TEXT, tokenizer=word_tokenizer(), allowed_overhead=1
    )
    assert over["state"] == "mismatch"


def test_non_model_specific_tokenizer_cannot_verify():
    rec = calibration_record(requested_tokens=5, consumed_tokens=5, text=TEXT, tokenizer=ReferenceTokenizer())
    assert (rec["state"], rec["reason"]) == ("unverified", "tokenizer_not_model_specific")
    assert rec["local_tokens"] is not None
    assert rec["tokenizer"]["model_specific"] is False


def test_no_tokenizer_or_no_text_is_unverified():
    rec = calibration_record(requested_tokens=5, consumed_tokens=5)
    assert (rec["state"], rec["reason"]) == ("unverified", "no_tokenizer")
    assert rec["local_tokens"] is None and rec["tokenizer"] is None
    rec = calibration_record(requested_tokens=5, consumed_tokens=5, tokenizer=word_tokenizer())
    assert rec["reason"] == "no_tokenizer"


def test_missing_server_count_is_unverified():
    rec = calibration_record(requested_tokens=5, consumed_tokens=None, text=TEXT, tokenizer=word_tokenizer())
    assert (rec["state"], rec["reason"]) == ("unverified", "no_server_count")
    assert rec["consumed_tokens"] is None  # never filled with a guess


def test_possible_truncation_without_local_count_is_not_claimed():
    rec = calibration_record(requested_tokens=4096, consumed_tokens=2048)
    assert (rec["state"], rec["reason"]) == ("unverified", "consumed_below_requested")


@pytest.mark.parametrize("bad", [-1, 1.5, "7", True, float("nan")])
def test_malformed_server_counts_give_a_typed_status(bad):
    rec = calibration_record(requested_tokens=5, consumed_tokens=bad, text=TEXT, tokenizer=word_tokenizer())
    assert rec["state"] == "unverified"
    assert rec["reason"] == "malformed_count"
    assert rec["consumed_tokens"] is None


def test_malformed_requested_count_is_reported():
    rec = calibration_record(requested_tokens=-5, consumed_tokens=5, text=TEXT, tokenizer=word_tokenizer())
    assert rec["reason"] == "malformed_count" and rec["requested_tokens"] is None
    with pytest.raises(TokenizerError):
        calibration_record(requested_tokens=5, consumed_tokens=5, allowed_overhead=-1)


def test_tokenizer_failures_map_to_typed_reasons():
    def unavailable(_text):
        raise TokenizerUnavailableError("gone")

    def broken(_text):
        raise RuntimeError("boom")

    for fn, reason in ((unavailable, "tokenizer_unavailable"), (broken, "tokenizer_error"), (lambda _t: -3, "malformed_count")):
        tok = CallableTokenizer("x", "1", fn)
        rec = calibration_record(requested_tokens=5, consumed_tokens=5, text=TEXT, tokenizer=tok)
        assert (rec["state"], rec["reason"]) == ("unverified", reason)
        assert rec["local_tokens"] is None


def test_unicode_text_is_counted_without_error():
    text = fixture_text("multilingual", 16)
    rec = calibration_record(requested_tokens=16, consumed_tokens=16, text=text, tokenizer=word_tokenizer())
    assert rec["state"] == "exact" and rec["local_tokens"] == 16


def test_record_is_json_serializable_and_stable():
    rec = calibration_record(requested_tokens=5, consumed_tokens=5, text=TEXT, tokenizer=word_tokenizer())
    assert json.loads(tc.dump_record(rec)) == rec
    assert tc.dump_record(rec) == tc.dump_record(dict(reversed(list(rec.items()))))


def test_checked_count():
    assert checked_count(0) == 0 and checked_count(10) == 10
    for bad in (-1, 1.0, None, True, "3"):
        with pytest.raises(TokenizerError) as info:
            checked_count(bad)
        assert info.value.code == "malformed_count"


# --- adapters -------------------------------------------------------------


def test_llama_server_tokenizer_uses_tokenize_endpoint():
    seen = {}

    def post(url, payload):
        seen["url"], seen["payload"] = url, payload
        return {"tokens": [1, 2, 3, 4]}

    tok = LlamaServerTokenizer("http://127.0.0.1:8080/", post=post)
    assert tok.count("hello world", add_special=True) == 4
    assert seen["url"] == "http://127.0.0.1:8080/tokenize"
    assert seen["payload"] == {"content": "hello world", "add_special": True}
    assert tok.model_specific and tok.name == "llama.cpp:/tokenize"


@pytest.mark.parametrize("response", [{}, {"tokens": "x"}, None, [1, 2]])
def test_llama_server_tokenizer_rejects_malformed_responses(response):
    tok = LlamaServerTokenizer("http://x", post=lambda *_: response)
    with pytest.raises(TokenizerError) as info:
        tok.count("a")
    assert info.value.code == "malformed_count"


def test_llama_server_tokenizer_wraps_transport_errors():
    def post(*_):
        raise ConnectionError("refused")

    with pytest.raises(TokenizerError) as info:
        LlamaServerTokenizer("http://x", post=post).count("a")
    assert info.value.code == "tokenizer_error"


def test_llama_server_tokenizer_default_transport_uses_httpx(monkeypatch):
    import httpx

    calls = {}

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"tokens": [1, 2]}

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.update(url=url, json=json, headers=headers, timeout=timeout)
        return Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    tok = LlamaServerTokenizer("http://h:1", headers={"Authorization": "Bearer t"}, timeout=5.0)
    assert tok.count("abc") == 2
    assert calls["url"] == "http://h:1/tokenize" and calls["timeout"] == 5.0
    assert calls["headers"] == {"Authorization": "Bearer t"}


def test_oversized_input_is_rejected_without_calling_the_tokenizer(monkeypatch):
    monkeypatch.setattr(tc, "MAX_INPUT_CHARS", 10)
    called = []
    tok = LlamaServerTokenizer("http://x", post=lambda *_: called.append(1) or {"tokens": []})
    with pytest.raises(TokenizerError) as info:
        tok.count("x" * 11)
    assert info.value.code == "input_too_large" and not called


def _install_fake_tokenizers(monkeypatch, ids):
    class FakeEncoding:
        def __init__(self, n):
            self.ids = list(range(n))

    class FakeTokenizer:
        @classmethod
        def from_file(cls, path):
            inst = cls()
            inst.path = path
            return inst

        def encode(self, text, add_special_tokens=False):
            return FakeEncoding(ids(text, add_special_tokens))

    module = types.ModuleType("tokenizers")
    module.Tokenizer = FakeTokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", module)


def test_huggingface_adapter_is_optional(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "tokenizers", None)  # import raises ImportError
    f = tmp_path / "tokenizer.json"
    f.write_text("{}")
    with pytest.raises(TokenizerUnavailableError):
        HuggingFaceTokenizer(f)


def test_huggingface_adapter_counts_with_a_local_file(monkeypatch, tmp_path):
    import importlib.metadata

    _install_fake_tokenizers(monkeypatch, lambda text, special: len(text.split()) + (1 if special else 0))
    f = tmp_path / "tokenizer.json"
    f.write_text("{}")
    tok = HuggingFaceTokenizer(f, version="0.20")
    assert tok.count("a b c") == 3 and tok.count("a b c", add_special=True) == 4
    assert tok.name == "tokenizers:tokenizer.json" and tok.version == "0.20" and tok.model_specific
    rec = calibration_record(requested_tokens=3, consumed_tokens=3, text="a b c", tokenizer=tok)
    assert rec["state"] == "exact"

    # package version is looked up when not given, and falls back to "unknown"
    monkeypatch.setattr(importlib.metadata, "version", lambda _pkg: "9.9.9")
    assert HuggingFaceTokenizer(f).version == "9.9.9"

    def _missing(_pkg: str) -> str:
        raise importlib.metadata.PackageNotFoundError("tokenizers")

    monkeypatch.setattr(importlib.metadata, "version", _missing)
    assert HuggingFaceTokenizer(f).version == "unknown"


def test_huggingface_adapter_error_paths(monkeypatch, tmp_path):
    _install_fake_tokenizers(monkeypatch, lambda *_: 1)
    with pytest.raises(TokenizerUnavailableError):
        HuggingFaceTokenizer(tmp_path / "missing.json")

    def failing_from_file(_cls, _path):
        raise ValueError("bad")

    module = sys.modules["tokenizers"]
    monkeypatch.setattr(module.Tokenizer, "from_file", classmethod(failing_from_file))
    f = tmp_path / "t.json"
    f.write_text("{}")
    with pytest.raises(TokenizerError):
        HuggingFaceTokenizer(f)

    _install_fake_tokenizers(monkeypatch, lambda *_: (_ for _ in ()).throw(RuntimeError("encode failed")))
    tok = HuggingFaceTokenizer(f)
    with pytest.raises(TokenizerError):
        tok.count("x")


def test_huggingface_adapter_rejects_malformed_and_oversized(monkeypatch, tmp_path):
    f = tmp_path / "t.json"
    f.write_text("{}")
    _install_fake_tokenizers(monkeypatch, lambda *_: 2)
    tok = HuggingFaceTokenizer(f)
    monkeypatch.setattr(tc, "MAX_INPUT_CHARS", 3)
    with pytest.raises(TokenizerError) as info:
        tok.count("long text")
    assert info.value.code == "input_too_large"


# --- fixtures and fitting -------------------------------------------------


def test_fixture_text_is_deterministic_and_covers_every_kind():
    assert tc.FIXTURE_KINDS == ("english", "german", "code", "multilingual", "special")
    for kind in tc.FIXTURE_KINDS:
        assert fixture_text(kind, 20) == fixture_text(kind, 20)
        assert len(fixture_text(kind, 20).split()) == 20
    assert fixture_text("english", 0) == ""
    assert "<|endoftext|>" in fixture_text("special", 7)
    with pytest.raises(ValueError):
        fixture_text("klingon", 3)
    with pytest.raises(ValueError):
        fixture_text("english", -1)


@pytest.mark.parametrize("target", [1, 7, 512, 4096, 8192])
@pytest.mark.parametrize("kind", ["english", "german", "multilingual", "special"])
def test_fit_hits_the_reference_targets_exactly_for_one_token_per_word(target, kind):
    fit = fit_text_to_tokens(word_tokenizer(), target, kind)
    assert fit["exact"] and fit["tokens"] == target
    assert len(fit["text"].split()) == target


def test_fit_with_multi_token_words_never_exceeds_the_target():
    fit = fit_text_to_tokens(ReferenceTokenizer(), 100, "code")  # punctuation splits words
    assert fit["tokens"] <= 100
    assert ReferenceTokenizer().count(fit["text"]) == fit["tokens"]
    # a tokenizer that counts 3 tokens per word cannot reach 100 exactly: closest below
    triple = CallableTokenizer("t3", "1", lambda text: 3 * len(text.split()))
    fit = fit_text_to_tokens(triple, 100)
    assert fit["tokens"] == 99 and not fit["exact"]


def test_fit_edge_cases():
    assert fit_text_to_tokens(word_tokenizer(), 0) == {"text": "", "tokens": 0, "exact": True, "kind": "english"}
    with pytest.raises(TokenizerError):
        fit_text_to_tokens(word_tokenizer(), -1)
    flat = CallableTokenizer("flat", "1", lambda text: 1 if text else 0)
    with pytest.raises(TokenizerError) as info:
        fit_text_to_tokens(flat, 5)
    assert info.value.code == "input_too_large"


def test_fitted_text_round_trips_through_a_calibration_record():
    fit = fit_text_to_tokens(word_tokenizer(), 512)
    rec = calibration_record(requested_tokens=512, consumed_tokens=512, text=fit["text"], tokenizer=word_tokenizer())
    assert rec["state"] == "exact" and rec["target_delta"] == 0
    cut = calibration_record(requested_tokens=512, consumed_tokens=400, text=fit["text"], tokenizer=word_tokenizer())
    assert cut["state"] == "truncated" and not is_verified(cut)


# --- summary --------------------------------------------------------------


def test_summary_requires_every_repetition_to_be_exact():
    good = calibration_record(requested_tokens=5, consumed_tokens=5, text=TEXT, tokenizer=word_tokenizer())
    bad = calibration_record(requested_tokens=5, consumed_tokens=3, text=TEXT, tokenizer=word_tokenizer())
    assert summarize_records([good, good]) == {"records": 2, "states": {"exact": 2}, "verified": True}
    mixed = summarize_records([good, bad])
    assert mixed["verified"] is False and mixed["states"] == {"exact": 1, "truncated": 1}
    assert summarize_records([]) == {"records": 0, "states": {}, "verified": False}
    assert summarize_records([{}])["states"] == {"unverified": 1}


def test_resolve_tokenizer_from_config(monkeypatch, tmp_path):
    assert tc.resolve_tokenizer_from_config({}) == (None, None)
    assert tc.resolve_tokenizer_from_config({"tokenizer_path": "  "}) == (None, None)
    assert tc.resolve_tokenizer_from_config({"tokenizer_path": "server"}) == (
        None,
        tc.REASON_TOKENIZER_UNAVAILABLE,
    )
    assert tc.resolve_tokenizer_from_config(
        {"tokenizer_path": "server"},
        base_url="http://127.0.0.1:8080",
        api_style="openai_completions",
    ) == (None, tc.REASON_TOKENIZER_UNAVAILABLE)

    tok, err = tc.resolve_tokenizer_from_config(
        {"tokenizer_path": "server"},
        base_url="http://127.0.0.1:8080",
        api_style="llama_cpp",
    )
    assert isinstance(tok, tc.LlamaServerTokenizer) and err is None

    _install_fake_tokenizers(monkeypatch, lambda text, _special: len(text.split()))
    missing_tok, missing_err = tc.resolve_tokenizer_from_config(
        {"tokenizer_path": "missing.json", "_config_dir": str(tmp_path)}
    )
    assert missing_tok is None and missing_err == tc.REASON_TOKENIZER_UNAVAILABLE

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text("{}", encoding="utf-8")
    hf_tok, hf_err = tc.resolve_tokenizer_from_config(
        {"tokenizer_path": "tokenizer.json", "_config_dir": str(tmp_path)}
    )
    assert isinstance(hf_tok, tc.HuggingFaceTokenizer) and hf_err is None
