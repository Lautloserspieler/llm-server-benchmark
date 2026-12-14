"""Strg+C waehrend llama-bench laeuft: Kindprozess wird beendet, der Abbruch wird weitergereicht."""

import io

import pytest

from llmbench import llama_bench


class _FakeMonitor:
    def __init__(self):
        self.pid = None

    def set_target_pid(self, pid):
        self.pid = pid

    def latest(self):
        return None


class _FakeProc:
    pid = 4711
    returncode = None

    def __init__(self, wait_effects):
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")
        self._effects = list(wait_effects)
        self.wait_calls = 0

    def wait(self, timeout=None):  # noqa: ARG002
        self.wait_calls += 1
        effect = self._effects.pop(0) if self._effects else None
        if isinstance(effect, BaseException):
            raise effect
        return 0


def test_keyboard_interrupt_kills_the_child_and_is_reraised(monkeypatch):
    proc = _FakeProc([KeyboardInterrupt()])
    killed = []
    monkeypatch.setattr(llama_bench.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(llama_bench, "kill_process_tree", killed.append)

    with pytest.raises(KeyboardInterrupt):
        llama_bench._execute(["llama-bench"], 60.0, _FakeMonitor(), None)

    assert killed == [proc]
    assert proc.wait_calls == 2  # zweites wait() wartet nach dem Beenden auf das Ende des Prozesses


def test_keyboard_interrupt_survives_a_failing_cleanup_wait(monkeypatch):
    proc = _FakeProc([KeyboardInterrupt(), RuntimeError("wait failed")])
    monkeypatch.setattr(llama_bench.subprocess, "Popen", lambda *_a, **_k: proc)
    monkeypatch.setattr(llama_bench, "kill_process_tree", lambda _proc: None)
    with pytest.raises(KeyboardInterrupt):
        llama_bench._execute(["llama-bench"], 60.0, _FakeMonitor(), None)


def test_normal_run_is_unchanged(monkeypatch):
    proc = _FakeProc([None])
    proc.returncode = 0
    monkeypatch.setattr(llama_bench.subprocess, "Popen", lambda *_a, **_k: proc)
    out, err, code, timed_out = llama_bench._execute(["llama-bench"], 60.0, _FakeMonitor(), None)
    assert (out, err, code, timed_out) == ("", "", 0, False)
