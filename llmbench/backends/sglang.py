"""SGLang-Backend (Beta): der Server laeuft als Docker-Container.

Implementiert Lebenszyklus (Image, Start, Bereitschaft, Stopp, Log-Sicherung),
OpenAI-kompatibles Streaming mit Telemetrie und den generischen HTTP-Kontext-/
OOM-Probe (mit Fake-HTTP-Server-Tests belegt). Die Hardware-Qualifikation auf
echter GPU (#206) steht noch aus, weshalb das Backend ausdruecklich als Beta
gekennzeichnet ist und ``kv_cache_observation`` vorerst ``False`` bleibt.

Das Image ``lmsysorg/sglang`` hat keinen Server als Entrypoint (nur das
NVIDIA-Startskript) und gibt keinen Port frei; Befehl und Port werden deshalb
hier gesetzt.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .base import BenchmarkBackend
from .capabilities import BackendCapabilities
from .http_probe import BackendStartupError, classify_startup_failure, probe_context_http
from .vllm import _looks_like_path
from .. import backend_setup, docker_backend
from ..endpoint import wait_health
from ..http_bench import API_STYLE_OPENAI_COMPLETIONS, run_http_bench
from ..i18n import _
from ..utils import auth_headers, redact_command
from ..vllm_setup import HF_CACHE_MOUNT, huggingface_environment

BACKEND_NAME = "sglang"

# SGLang lauscht standardmaessig auf 30000; nach aussen wird der Port aus
# endpoint.base_url veroeffentlicht.
CONTAINER_PORT = 30000
DEFAULT_HOST_PORT = 30000
DEFAULT_BASE_URL = f"http://127.0.0.1:{DEFAULT_HOST_PORT}"

# Lokale Modelle werden schreibgeschuetzt eingehaengt, der HF-Cache liegt in einem
# benannten Volume (gleiche Aufraeum-Logik wie bei vLLM).
MODEL_MOUNT = "/models"

# SGLang empfiehlt fuer Mehr-GPU-/grosse Modelle deutlich mehr als Dockers 64 MB.
SHM_SIZE = "32g"

STARTUP_TIMEOUT_SECONDS = 1800.0

LAUNCH_COMMAND = ["python3", "-m", "sglang.launch_server"]


class SglangBackend(BenchmarkBackend):
    """Startet SGLang als Container und misst ueber den OpenAI-kompatiblen Endpoint."""

    # Beta-Faehigkeiten (durch Unit- und Fake-HTTP-Server-Tests belegt).
    # kv_cache_observation, quantization und multi_model bleiben False.
    capabilities = BackendCapabilities(
        endpoint=True,
        streaming=True,
        concurrency=True,
        long_context=True,
        kv_cache_observation=False,
        oom_probe=True,
        quantization=False,
        multi_model=False,
    )

    def __init__(
        self,
        image: str,
        endpoint_cfg: dict[str, Any] | None = None,
        root: Path | str | None = None,
        container_name: str | None = None,
    ):
        self.image = image
        self.endpoint_cfg: dict[str, Any] = dict(endpoint_cfg or {})
        self.root = Path(root) if root else Path.cwd()
        self.container_name = container_name or backend_setup.container_name(BACKEND_NAME)
        self.volume_name = backend_setup.volume_name(BACKEND_NAME)
        self.container_id: str | None = None
        self.command: str | None = None
        self.base_url: str = str(self.endpoint_cfg.get("base_url") or DEFAULT_BASE_URL)
        self.target_pid: int | None = None
        self._log_path: Path | None = None

    # ------------------------------------------------------------- Container

    def _host_port(self, endpoint_cfg: dict[str, Any]) -> int:
        parsed = urlparse(str(endpoint_cfg.get("base_url") or DEFAULT_BASE_URL))
        return parsed.port or DEFAULT_HOST_PORT

    def _base_url_for(self, endpoint_cfg: dict[str, Any]) -> str:
        return str(endpoint_cfg.get("base_url") or DEFAULT_BASE_URL)

    def _model_reference(self, model_path: str) -> tuple[str, dict[str, str]]:
        """(Modellangabe im Container, Volume-Zuordnung)."""
        volumes: dict[str, str] = {self.volume_name: HF_CACHE_MOUNT}
        if not _looks_like_path(model_path):
            # Hugging-Face-Repo-Kennung: SGLang laedt selbst in den Cache.
            return str(model_path), volumes

        path = Path(model_path)
        if path.is_dir():
            volumes[f"{path.resolve()}"] = f"{MODEL_MOUNT}:ro"
            return MODEL_MOUNT, volumes

        volumes[f"{path.parent.resolve()}"] = f"{MODEL_MOUNT}:ro"
        return f"{MODEL_MOUNT}/{path.name}", volumes

    def _serve_args(
        self,
        model_ref: str,
        profile: dict[str, Any],
        endpoint_cfg: dict[str, Any],
    ) -> list[str]:
        """Befehl und Argumente fuer ``python3 -m sglang.launch_server``."""
        args = [
            *LAUNCH_COMMAND,
            "--model-path", model_ref,
            "--host", "0.0.0.0",
            "--port", str(CONTAINER_PORT),
        ]
        context_size = endpoint_cfg.get("context_size")
        if context_size:
            args.extend(["--context-length", str(int(context_size))])

        tensor_parallel = profile.get("tensor_parallel_size")
        if tensor_parallel:
            args.extend(["--tp-size", str(int(tensor_parallel))])
        if profile.get("quantization"):
            args.extend(["--quantization", str(profile["quantization"])])
        if profile.get("gpu_memory_utilization") is not None:
            args.extend(["--mem-fraction-static", str(float(profile["gpu_memory_utilization"]))])
        if profile.get("dtype"):
            args.extend(["--dtype", str(profile["dtype"])])

        api_key = endpoint_cfg.get("api_key")
        if api_key:
            args.extend(["--api-key", str(api_key)])
        for item in profile.get("additional_args", []) or []:
            args.append(str(item))
        return args

    def _printable(self, args: list[str]) -> str:
        return f"docker run {self.image} {redact_command(args)}"

    def _start(
        self,
        model_path: str,
        profile: dict[str, Any],
        endpoint_cfg: dict[str, Any],
        log: Any = None,
    ) -> tuple[str, str]:
        """Gemeinsamer Startpfad fuer begin_profile und start_server."""
        backend_setup.ensure_backend(BACKEND_NAME, self.root, self.image, log=log)

        model_ref, volumes = self._model_reference(model_path)
        args = self._serve_args(model_ref, profile, endpoint_cfg)

        # Ein Rest aus einem abgebrochenen Lauf wuerde den Namen blockieren.
        docker_backend.stop_container(self.container_name, log=log)

        container_id = docker_backend.run_container(
            self.container_name,
            self.image,
            args,
            gpu=True,
            port_map={self._host_port(endpoint_cfg): CONTAINER_PORT},
            volumes=volumes,
            log=log,
            extra_args=["--shm-size", SHM_SIZE],
            forward_env=huggingface_environment(),
        )
        self.container_id = container_id
        self.command = self._printable(args)
        self.base_url = self._base_url_for(endpoint_cfg)
        self.target_pid = docker_backend.container_pid(self.container_name)
        return container_id, self.command

    def _stop(self) -> None:
        if self.container_id is None and not docker_backend.container_exists(self.container_name):
            return
        self._capture_logs()
        docker_backend.stop_container(self.container_name)
        self.container_id = None
        self.target_pid = None

    def _capture_logs(self) -> None:
        """Containerausgabe sichern - das Gegenstueck zur llama-server.log."""
        if not self._log_path:
            return
        with contextlib.suppress(Exception):
            text = docker_backend.container_logs(self.container_name)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_path.write_text(text, encoding="utf-8")

    def _headers(self) -> dict[str, str]:
        return auth_headers(self.endpoint_cfg)

    # -------------------------------------------------------- Profil-Hooks

    def begin_profile(
        self,
        model_path: str,
        profile: dict[str, Any],
        bench_cfg: dict[str, Any],  # noqa: ARG002 - Kontextgroesse kommt aus endpoint_cfg
        out_dir: Path,
    ) -> None:
        """Startet den Server einmal pro Profil statt einmal pro Testart."""
        self._log_path = Path(out_dir) / "sglang-server.log"
        try:
            self._start(model_path, profile, self.endpoint_cfg)
            timeout = float(self.endpoint_cfg.get("startup_timeout_seconds") or STARTUP_TIMEOUT_SECONDS)
            self.wait_health(self.base_url, timeout, self._headers())
        except BaseException as exc:
            # Ctrl+C beim Start darf keinen eigenen Container zuruecklassen, auch
            # nicht, wenn der Docker-Log-Endpunkt selbst nicht antwortet.
            logs = ""
            with contextlib.suppress(Exception):
                logs = docker_backend.container_logs(self.container_name, tail=80)
            self._capture_logs()
            try:
                docker_backend.stop_container(self.container_name)
            finally:
                self.container_id = None
                self.target_pid = None
            if not isinstance(exc, Exception):
                raise
            raise BackendStartupError(
                _("SGLang-Container wurde nicht bereit: {exc}").format(exc=exc)
                + (f"\n{_('Container-Log (Ende):')}\n{logs[-2000:]}" if logs else ""),
                classify_startup_failure(exc, logs),
            ) from exc

    def end_profile(self) -> None:
        self._stop()

    # ------------------------------------------------------------ Messungen

    def run_benchmark(
        self,
        model_path: str,  # noqa: ARG002 - das Modell ist bereits in begin_profile geladen worden
        profile: dict[str, Any],
        kind: str,
        out_dir: Path,
        bench_cfg: dict[str, Any],
        on_progress=None,
    ) -> dict[str, Any]:
        if self.container_id is None:
            return {
                "kind": kind,
                "status": "failed",
                "error": (
                    "Es laeuft kein SGLang-Container. run_benchmark erwartet, dass "
                    "begin_profile den Server bereits gestartet hat."
                ),
            }
        return run_http_bench(
            self.base_url,
            self._headers(),
            bench_cfg,
            profile,
            kind,
            Path(out_dir),
            on_progress=on_progress,
            backend_name=BACKEND_NAME,
            target_pid=self.target_pid,
        )

    # --------------------------------------------------------- Endpoint-Pfad

    async def probe_context(
        self,
        base_url: str,
        prompt_target: int,
        endpoint_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        """Kontext-/OOM-Probe ueber den HTTP-Endpoint (siehe ``http_probe``)."""
        return await probe_context_http(base_url, prompt_target, endpoint_cfg, api_style=API_STYLE_OPENAI_COMPLETIONS)

    def prepare_endpoint_config(self, endpoint_cfg: dict[str, Any]) -> dict[str, Any]:
        cfg = dict(endpoint_cfg)
        cfg["api_style"] = API_STYLE_OPENAI_COMPLETIONS
        return cfg

    def start_server(
        self,
        model_path: str,
        profile: dict[str, Any],
        endpoint_cfg: dict[str, Any],
        bench_cfg: dict[str, Any],  # noqa: ARG002 - Batchgroessen sind llama.cpp-spezifisch
        log_path: Path,
    ) -> tuple[Any, str]:
        """Fuer den Endpoint-Lasttest. Liefert den Containernamen als "Prozess"."""
        self.endpoint_cfg = dict(endpoint_cfg or {})
        self._log_path = Path(log_path)
        try:
            container_id, command = self._start(model_path, profile, self.endpoint_cfg)
        except BaseException:
            if self.container_id is not None:
                self.stop_server(None)
            raise
        return _ContainerHandle(self.container_name, container_id, self.target_pid), command

    def stop_server(self, proc: Any) -> None:
        name = getattr(proc, "name", None) or self.container_name
        if self._log_path:
            self._capture_logs()
        docker_backend.stop_container(name)
        self.container_id = None
        self.target_pid = None

    def wait_health(
        self,
        base_url: str,
        timeout_s: float,
        headers: dict[str, str] | None = None,
        proc: Any = None,
    ) -> float:
        # SGLang liefert /health ueber den veroeffentlichten Port, wie llama-server.
        handle_name = getattr(proc, "name", None)
        name = handle_name or self.container_name
        # Extern verwaltete HTTP-Endpunkte haben keinen lokalen Docker-Lebenszyklus.
        check_alive = (lambda: docker_backend.check_container_alive(name)) if handle_name or self.container_id else None
        return wait_health(base_url, timeout_s, headers, check_alive=check_alive)


class _ContainerHandle:
    """Steht im Endpoint-Pfad an der Stelle, an der llama.cpp ein Popen liefert."""

    def __init__(self, name: str, container_id: str, pid: int | None):
        self.name = name
        self.container_id = container_id
        self.pid = pid
