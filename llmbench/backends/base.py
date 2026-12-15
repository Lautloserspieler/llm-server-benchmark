from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

from .capabilities import BackendCapabilities, BackendCapabilityError


class BenchmarkBackend(abc.ABC):
    """Abstract base class for LLM benchmark backends."""

    capabilities = BackendCapabilities()

    def supports(self, capability: str) -> bool:
        """Return whether this llmbench adapter supports an optional feature."""
        return self.capabilities.supports(capability)

    @abc.abstractmethod
    def run_benchmark(
        self,
        model_path: str,
        profile: dict[str, Any],
        kind: str,
        out_dir: Path,
        bench_cfg: dict[str, Any],
        on_progress=None
    ) -> dict[str, Any]:
        """Runs a specific benchmark test."""
        raise NotImplementedError
    @abc.abstractmethod
    def start_server(
        self,
        model_path: str,
        profile: dict[str, Any],
        endpoint_cfg: dict[str, Any],
        bench_cfg: dict[str, Any],
        log_path: Path
    ) -> tuple[Any, str]:
        """Starts the server for endpoint testing."""
        raise NotImplementedError
    @abc.abstractmethod
    def stop_server(self, proc: Any) -> None:
        """Stops the running server."""
        raise NotImplementedError
    @abc.abstractmethod
    def wait_health(
        self, base_url: str, timeout_s: float, headers: dict[str, str] | None = None, proc: Any = None
    ) -> float:
        """Waits for the server to become healthy.

        ``proc`` is the handle returned by ``start_server``; backends that can
        detect a server that already exited should fail fast with its reason.
        """
        raise NotImplementedError
    # ------------------------------------------------------------- Lifecycle
    # Optional hooks, deliberately concrete and no-op by default.
    #
    # llama.cpp needs nothing here: ``run_benchmark`` shells out to the
    # ``llama-bench`` binary, which starts and stops its own process per call.
    # HTTP-only backends (vLLM and Ollama) have no such tool - they must
    # bring up a server and measure against it. Starting that server once per
    # profile instead of once per benchmark kind saves two slow startups per
    # profile, which is why these hooks wrap the whole kind loop rather than a
    # single ``run_benchmark`` call.
    #
    # Making them abstract would force every existing backend to grow two empty
    # methods, so they stay optional.

    # B027 flags empty non-abstract methods on an ABC. Here that is the point:
    # these hooks must stay optional so that LlamaCppBackend keeps working
    # unchanged, without two empty overrides it does not need.
    def begin_profile(  # noqa: B027
        self,
        model_path: str,  # noqa: ARG002 - part of the hook contract, unused by default
        profile: dict[str, Any],  # noqa: ARG002 - part of the hook contract, unused by default
        bench_cfg: dict[str, Any],  # noqa: ARG002 - part of the hook contract, unused by default
        out_dir: Path,  # noqa: ARG002 - part of the hook contract, unused by default
    ) -> None:
        """Called once before all benchmark kinds of a profile. No-op by default."""

    def end_profile(self) -> None:  # noqa: B027
        """Called once after all benchmark kinds of a profile. No-op by default."""

    def prepare_endpoint_config(self, endpoint_cfg: dict[str, Any]) -> dict[str, Any]:
        """Return backend-specific settings for the shared endpoint load client."""
        return dict(endpoint_cfg)

    async def probe_context(  # noqa: B027
        self,
        base_url: str,  # noqa: ARG002
        prompt_target: int,  # noqa: ARG002
        endpoint_cfg: dict[str, Any],  # noqa: ARG002
    ) -> dict[str, Any]:
        """Probe a context target for backends exposing the oom_probe capability."""
        raise BackendCapabilityError("Backend unterstuetzt keinen Kontext-/OOM-Probe.")

    def collect_kv_cache_observations(  # noqa: B027
        self,
        model_path: str,  # noqa: ARG002
        profile: dict[str, Any],  # noqa: ARG002
        bench_cfg: dict[str, Any],  # noqa: ARG002
        out_dir: Path,  # noqa: ARG002
        phase: str,  # noqa: ARG002
    ) -> list[Any]:
        """Return runtime-effective KV-cache candidates for one profile.

        The runner treats this as best-effort and normalizes candidates only
        after a profile has finished.  Returning an empty list is intentional.
        """
        return []
