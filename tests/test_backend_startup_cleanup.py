"""Owned containers must be cleaned up even when profile startup is interrupted."""

from __future__ import annotations

import pytest

from llmbench import docker_backend
from llmbench.backends.http_probe import BackendStartupError
from llmbench.backends.ollama import OllamaBackend
from llmbench.backends.vllm import VllmBackend


@pytest.mark.parametrize("backend_cls", [OllamaBackend, VllmBackend])
@pytest.mark.parametrize("phase", ["preparation", "health"])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, TimeoutError])
@pytest.mark.parametrize("logs_available", [True, False])
def test_failed_profile_start_cleans_up_and_preserves_failure(
    monkeypatch, tmp_path, backend_cls, phase, failure, logs_available,
):
    backend = backend_cls("registry.invalid/backend@sha256:fixture", root=tmp_path)
    stopped = []
    original = failure("startup interrupted" if failure is KeyboardInterrupt else "startup timed out")

    def start(*_args):
        backend.container_id = "owned-container"
        backend.target_pid = 1234
        if isinstance(backend, OllamaBackend):
            backend._created_model = "imported-model"
        if phase == "preparation":
            raise original

    def health(*_args):
        raise original

    def logs(*_args, **_kwargs):
        if not logs_available:
            raise RuntimeError("log endpoint unavailable")
        return "backend startup log"

    monkeypatch.setattr(backend, "_start", start)
    monkeypatch.setattr(backend, "wait_health", health)
    monkeypatch.setattr(docker_backend, "container_logs", logs)
    monkeypatch.setattr(docker_backend, "stop_container", stopped.append)

    expected = KeyboardInterrupt if failure is KeyboardInterrupt else BackendStartupError
    with pytest.raises(expected) as caught:
        backend.begin_profile("model", {}, {}, tmp_path)

    assert stopped == [backend.container_name]
    assert backend.container_id is None
    assert backend.target_pid is None
    if isinstance(backend, OllamaBackend):
        assert backend._created_model is None
    if failure is KeyboardInterrupt:
        assert caught.value is original
    else:
        assert caught.value.__cause__ is original
        assert caught.value.failure_category == "startup_timeout"
    if logs_available:
        log_name = "ollama-server.log" if isinstance(backend, OllamaBackend) else "vllm-server.log"
        assert (tmp_path / log_name).read_text(encoding="utf-8") == "backend startup log"


@pytest.mark.parametrize("backend_cls", [OllamaBackend, VllmBackend])
@pytest.mark.parametrize("failure", [KeyboardInterrupt, RuntimeError])
def test_endpoint_start_failure_before_handle_return_stops_owned_container(monkeypatch, tmp_path, backend_cls, failure):
    backend = backend_cls("registry.invalid/backend@sha256:fixture", root=tmp_path)
    original = failure("preparation failed before returning a handle")
    stopped = []

    def start(*_args):
        backend.container_id = "owned-container"
        backend.target_pid = 1234
        if isinstance(backend, OllamaBackend):
            backend._created_model = "partial-import"
        raise original

    def unavailable_logs(*_args, **_kwargs):
        raise RuntimeError("logs unavailable")

    monkeypatch.setattr(backend, "_start", start)
    monkeypatch.setattr(docker_backend, "container_logs", unavailable_logs)
    monkeypatch.setattr(docker_backend, "stop_container", stopped.append)

    with pytest.raises(failure) as caught:
        backend.start_server("model", {}, {}, {}, tmp_path / "server.log")

    assert caught.value is original
    assert stopped == [backend.container_name]
    assert backend.container_id is None
    assert backend.target_pid is None
    if isinstance(backend, OllamaBackend):
        assert backend._created_model is None
