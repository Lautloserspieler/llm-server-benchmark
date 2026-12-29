"""SglangBackend (Vorschau) gegen gemockte docker_backend-Funktionen. Kein echtes Docker."""

import json
import re
from pathlib import Path

import pytest

from llmbench import backend_setup, config
from llmbench.backends import get_backend, get_backend_capabilities
from llmbench.backends.sglang import CONTAINER_PORT, LAUNCH_COMMAND, MODEL_MOUNT, SglangBackend

IMAGE = "lmsysorg/sglang:v1.0.0"


@pytest.fixture
def docker(monkeypatch):
    """Ersetzt den Container-Lebenszyklus und protokolliert die Aufrufe."""

    class _Fake:
        def __init__(self):
            self.runs: list[dict] = []
            self.stopped: list[str] = []
            self.pid: int | None = 4242
            self.existing = False

        def run_container(self, name, image, args, **kwargs):
            self.runs.append({"name": name, "image": image, "args": list(args), **kwargs})
            return "CONTAINERID"

        def stop_container(self, name, log=None):  # noqa: ARG002
            self.stopped.append(name)

        def container_pid(self, _name):
            return self.pid

        def container_exists(self, _name):
            return self.existing

        def container_logs(self, _name, tail=None):  # noqa: ARG002
            return "server log"

    fake = _Fake()
    for name in ("run_container", "stop_container", "container_pid", "container_exists", "container_logs"):
        monkeypatch.setattr("llmbench.backends.sglang.docker_backend." + name, getattr(fake, name))
    monkeypatch.setattr("llmbench.backends.sglang.backend_setup.ensure_backend", lambda *_a, **_k: {"image": IMAGE})
    monkeypatch.setattr("llmbench.backends.sglang.wait_health", lambda *_a, **_k: 1.5)
    return fake


def _backend(**kwargs):
    endpoint_cfg = kwargs.pop("endpoint_cfg", {"base_url": "http://127.0.0.1:30000", "context_size": 32768})
    return SglangBackend(IMAGE, endpoint_cfg=endpoint_cfg, **kwargs)


# --------------------------------------------------------------- Beta-Status


def test_sglang_is_selectable_in_beta():
    assert "sglang" in config.VALID_BACKENDS
    assert "sglang" in backend_setup.SUPPORTED_BACKENDS
    assert backend_setup.SUPPORTED_BACKENDS == ("ollama", "sglang", "vllm")


def test_capabilities_expose_validated_beta_features_only():
    caps = SglangBackend.capabilities.to_dict()
    assert caps == {
        "endpoint": True,
        "streaming": True,
        "concurrency": True,
        "long_context": True,
        "kv_cache_observation": False,
        "oom_probe": True,
        "quantization": False,
        "multi_model": False,
    }
    assert get_backend_capabilities({"tools": {"backend": "sglang"}}) is SglangBackend.capabilities


def test_default_image_is_pinned_by_tag_and_digest():
    image = backend_setup.DEFAULT_SGLANG_IMAGE
    assert re.fullmatch(r"lmsysorg/sglang:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", image)
    assert backend_setup.default_image("sglang") == image
    assert backend_setup.container_name("sglang") == "llmbench-sglang"
    assert backend_setup.volume_name("sglang") == "llmbench-sglang-cache"


def test_factory_builds_backend_with_default_or_configured_image(tmp_path: Path):
    cfg = {
        "tools": {"backend": "sglang"},
        "endpoint": {"base_url": "http://127.0.0.1:30000"},
        "_config_dir": str(tmp_path),
    }
    backend = get_backend(cfg)
    assert isinstance(backend, SglangBackend)
    assert backend.image == backend_setup.DEFAULT_SGLANG_IMAGE and backend.root == tmp_path
    cfg["tools"]["sglang_image"] = "lmsysorg/sglang:v9"
    assert get_backend(cfg).image == "lmsysorg/sglang:v9"


# ----------------------------------------------------------- Install/Uninstall


@pytest.fixture
def setup_docker(monkeypatch):
    calls: list[tuple] = []
    images: set[str] = set()
    monkeypatch.setattr(backend_setup.docker_backend, "docker_available", lambda: True)
    monkeypatch.setattr(backend_setup.docker_backend, "image_exists", lambda image: image in images)
    monkeypatch.setattr(backend_setup.docker_backend, "image_digest", lambda image: image.split("@")[0] + "@sha256:x")
    monkeypatch.setattr(
        backend_setup.docker_backend,
        "pull_image",
        lambda image, **_kw: (calls.append(("pull", image)), images.add(image)),
    )
    monkeypatch.setattr(
        backend_setup.docker_backend, "stop_container", lambda name, **_kw: calls.append(("stop", name))
    )
    monkeypatch.setattr(backend_setup.docker_backend, "remove_image", lambda image, **_kw: calls.append(("rmi", image)))
    monkeypatch.setattr(
        backend_setup.docker_backend, "remove_volume", lambda name, **_kw: calls.append(("rmvol", name))
    )
    return calls


def test_install_and_uninstall_are_symmetric(setup_docker, tmp_path: Path):
    state = backend_setup.ensure_backend("sglang", tmp_path)
    assert state["backend"] == "sglang" and state["container"] == "llmbench-sglang"
    assert state["volume"] == "llmbench-sglang-cache"
    assert backend_setup.is_installed("sglang", tmp_path)
    assert (
        json.loads(backend_setup.state_file("sglang", tmp_path).read_text(encoding="utf-8"))["image"]
        == backend_setup.DEFAULT_SGLANG_IMAGE
    )

    backend_setup.remove_backend("sglang", tmp_path)
    assert not backend_setup.is_installed("sglang", tmp_path)
    assert ("stop", "llmbench-sglang") in setup_docker
    assert ("rmi", backend_setup.DEFAULT_SGLANG_IMAGE) in setup_docker
    # Modelle bleiben ohne --purge-models erhalten.
    assert not any(call[0] == "rmvol" for call in setup_docker)

    backend_setup.ensure_backend("sglang", tmp_path)
    backend_setup.remove_backend("sglang", tmp_path, purge_models=True)
    assert ("rmvol", "llmbench-sglang-cache") in setup_docker


def test_uninstall_without_install_is_clean(setup_docker, tmp_path: Path):
    backend_setup.remove_backend("sglang", tmp_path)
    assert not backend_setup.is_installed("sglang", tmp_path)
    assert setup_docker  # Container/Image werden trotzdem versucht zu entfernen


# ------------------------------------------------------------- begin_profile


def test_begin_profile_starts_container_with_launch_command(docker, tmp_path: Path):
    backend = _backend()
    backend.begin_profile("/models/Qwen3-8B", {"name": "SGLang"}, {}, tmp_path)

    run = docker.runs[0]
    assert run["image"] == IMAGE and run["name"] == "llmbench-sglang" and run["gpu"] is True
    assert run["extra_args"] == ["--shm-size", "32g"]
    args = run["args"]
    assert args[: len(LAUNCH_COMMAND)] == LAUNCH_COMMAND
    assert args[args.index("--model-path") + 1] == f"{MODEL_MOUNT}/Qwen3-8B"
    assert args[args.index("--host") + 1] == "0.0.0.0"
    assert args[args.index("--port") + 1] == str(CONTAINER_PORT)
    assert args[args.index("--context-length") + 1] == "32768"
    assert run["port_map"] == {30000: CONTAINER_PORT}
    assert run["volumes"][str(Path("/models/Qwen3-8B").parent.resolve())] == f"{MODEL_MOUNT}:ro"
    assert backend.container_id == "CONTAINERID"


def test_begin_profile_passes_profile_fields(docker, tmp_path: Path):
    backend = _backend()
    backend.begin_profile(
        "/models/M",
        {"tensor_parallel_size": 2, "quantization": "fp8", "gpu_memory_utilization": 0.85, "dtype": "bfloat16"},
        {},
        tmp_path,
    )
    args = docker.runs[0]["args"]
    assert args[args.index("--tp-size") + 1] == "2"
    assert args[args.index("--quantization") + 1] == "fp8"
    assert args[args.index("--mem-fraction-static") + 1] == "0.85"
    assert args[args.index("--dtype") + 1] == "bfloat16"


def test_begin_profile_omits_unset_profile_fields(docker, tmp_path: Path):
    _backend().begin_profile("/models/M", {"name": "Full-GPU", "gpu_layers": -1}, {}, tmp_path)
    args = docker.runs[0]["args"]
    for flag in ("--tp-size", "--quantization", "--mem-fraction-static", "--dtype", "--api-key"):
        assert flag not in args


def test_begin_profile_publishes_port_from_base_url(docker, tmp_path: Path):
    backend = _backend(endpoint_cfg={"base_url": "http://127.0.0.1:9100", "context_size": 4096})
    backend.begin_profile("/models/M", {}, {}, tmp_path)
    assert docker.runs[0]["port_map"] == {9100: CONTAINER_PORT}
    # ohne Port in der URL gilt der SGLang-Standard
    other = _backend(endpoint_cfg={"base_url": "http://localhost"})
    other.begin_profile("/models/M", {}, {}, tmp_path)
    assert docker.runs[1]["port_map"] == {30000: CONTAINER_PORT}


def test_model_directory_and_file_mounts(docker, tmp_path: Path):
    model_dir = tmp_path / "Qwen3-8B"
    model_dir.mkdir()
    _backend().begin_profile(str(model_dir), {}, {}, tmp_path)
    assert docker.runs[0]["volumes"][str(model_dir.resolve())] == f"{MODEL_MOUNT}:ro"
    assert docker.runs[0]["args"][docker.runs[0]["args"].index("--model-path") + 1] == MODEL_MOUNT

    model_file = tmp_path / "model.safetensors"
    model_file.write_bytes(b"x")
    _backend().begin_profile(str(model_file), {}, {}, tmp_path)
    assert docker.runs[1]["volumes"][str(tmp_path.resolve())] == f"{MODEL_MOUNT}:ro"
    assert (
        docker.runs[1]["args"][docker.runs[1]["args"].index("--model-path") + 1] == f"{MODEL_MOUNT}/model.safetensors"
    )


def test_huggingface_repo_id_is_not_mounted(docker, tmp_path: Path):
    _backend().begin_profile("Qwen/Qwen3-8B", {}, {}, tmp_path)
    run = docker.runs[0]
    assert run["args"][run["args"].index("--model-path") + 1] == "Qwen/Qwen3-8B"
    assert MODEL_MOUNT not in run["volumes"].values()
    assert "llmbench-sglang-cache" in run["volumes"]


def test_begin_profile_clears_stale_container_first(docker, tmp_path: Path):
    _backend().begin_profile("/models/M", {}, {}, tmp_path)
    assert docker.stopped[0] == "llmbench-sglang"


def test_container_pid_is_recorded_and_optional(docker, tmp_path: Path):
    backend = _backend()
    backend.begin_profile("/models/M", {}, {}, tmp_path)
    assert backend.target_pid == 4242
    docker.pid = None
    other = _backend()
    other.begin_profile("/models/M", {}, {}, tmp_path)
    assert other.target_pid is None


def test_begin_profile_cleans_up_and_reports_logs_on_failure(docker, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "llmbench.backends.sglang.wait_health", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("kein /health"))
    )
    backend = _backend()
    with pytest.raises(RuntimeError, match="nicht bereit"):
        backend.begin_profile("/models/M", {}, {}, tmp_path)
    assert backend.container_id is None
    assert docker.stopped.count("llmbench-sglang") >= 2
    assert (tmp_path / "sglang-server.log").exists()


def test_keyboard_interrupt_during_startup_still_removes_the_container(docker, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "llmbench.backends.sglang.wait_health", lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    backend = _backend()
    with pytest.raises(KeyboardInterrupt):
        backend.begin_profile("/models/M", {}, {}, tmp_path)
    assert backend.container_id is None and docker.stopped.count("llmbench-sglang") >= 2


def test_startup_failure_survives_unavailable_docker_logs(docker, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "llmbench.backends.sglang.wait_health", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("x"))
    )
    monkeypatch.setattr(
        "llmbench.backends.sglang.docker_backend.container_logs",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no logs")),
    )
    with pytest.raises(RuntimeError, match="nicht bereit"):
        _backend().begin_profile("/models/M", {}, {}, tmp_path)
    assert docker.stopped.count("llmbench-sglang") >= 2


# -------------------------------------------------------------- run_benchmark


@pytest.mark.usefixtures("docker")
def test_run_benchmark_delegates_to_run_http_bench(tmp_path: Path, monkeypatch):
    captured = {}

    def _fake(base_url, headers, _bench_cfg, _profile, kind, out_dir, _on_progress=None, **kwargs):
        captured.update({"base_url": base_url, "headers": headers, "kind": kind, "out_dir": out_dir, **kwargs})
        return {"status": "ok", "kind": kind}

    monkeypatch.setattr("llmbench.backends.sglang.run_http_bench", _fake)
    backend = _backend()
    backend.begin_profile("/models/M", {}, {}, tmp_path)
    assert backend.run_benchmark("/models/M", {}, "prompt", tmp_path, {"repetitions": 2}) == {
        "status": "ok",
        "kind": "prompt",
    }
    assert captured["base_url"] == "http://127.0.0.1:30000"
    assert captured["backend_name"] == "sglang" and captured["target_pid"] == 4242


@pytest.mark.usefixtures("docker")
def test_run_benchmark_without_running_container_fails_clearly(tmp_path: Path):
    result = _backend().run_benchmark("/models/M", {}, "prompt", tmp_path, {})
    assert result["status"] == "failed" and "begin_profile" in result["error"]


@pytest.mark.usefixtures("docker")
def test_run_benchmark_forwards_api_key_header(tmp_path: Path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "llmbench.backends.sglang.run_http_bench",
        lambda _u, headers, *_a, **_k: captured.setdefault("headers", headers) or {"status": "ok"},
    )
    backend = _backend(endpoint_cfg={"base_url": "http://127.0.0.1:30000", "api_key": "tok"})
    backend.begin_profile("/models/M", {}, {}, tmp_path)
    backend.run_benchmark("/models/M", {}, "prompt", tmp_path, {})
    assert captured["headers"] == {"Authorization": "Bearer tok"}


# ------------------------------------------------------------ end_profile & Co


def test_end_profile_stops_container_and_writes_log(docker, tmp_path: Path):
    backend = _backend()
    backend.begin_profile("/models/M", {}, {}, tmp_path)
    docker.stopped.clear()
    backend.end_profile()
    assert docker.stopped == ["llmbench-sglang"]
    assert backend.container_id is None and backend.target_pid is None
    assert (tmp_path / "sglang-server.log").read_text(encoding="utf-8") == "server log"


def test_end_profile_without_container_is_noop(docker):
    _backend().end_profile()
    assert docker.stopped == []


def test_end_profile_stops_leftover_container_even_without_handle(docker):
    docker.existing = True
    backend = _backend()
    backend.end_profile()
    assert docker.stopped == ["llmbench-sglang"]


# --------------------------------------------------------- Endpoint-Lasttest


def test_prepare_endpoint_config_selects_openai_completions():
    assert _backend().prepare_endpoint_config({"base_url": "x"})["api_style"] == "openai_completions"


def test_start_server_and_stop_server(docker, tmp_path: Path):
    backend = _backend()
    proc, command = backend.start_server(
        "/models/M", {}, {"base_url": "http://127.0.0.1:30000", "context_size": 8192}, {}, tmp_path / "sglang.log"
    )
    assert proc.name == "llmbench-sglang" and proc.pid == 4242 and proc.container_id == "CONTAINERID"
    assert "--model-path" in command
    docker.stopped.clear()
    backend.stop_server(proc)
    assert docker.stopped == ["llmbench-sglang"] and backend.container_id is None
    assert (tmp_path / "sglang.log").read_text(encoding="utf-8") == "server log"


@pytest.mark.usefixtures("docker")
def test_start_server_redacts_api_key_in_printable_command(tmp_path: Path):
    _proc, command = _backend().start_server(
        "/models/M", {}, {"base_url": "http://127.0.0.1:30000", "api_key": "topsecret"}, {}, tmp_path / "s.log"
    )
    assert "topsecret" not in command and "***" in command


def test_start_server_failure_cleans_up(docker, tmp_path: Path, monkeypatch):
    backend = _backend()

    def boom(*_a, **_k):
        backend.container_id = "CONTAINERID"  # Container lief schon, danach Fehler
        raise RuntimeError("pid lookup failed")

    monkeypatch.setattr("llmbench.backends.sglang.docker_backend.container_pid", boom)
    with pytest.raises(RuntimeError, match="pid lookup"):
        backend.start_server("/models/M", {}, {}, {}, tmp_path / "s.log")
    assert backend.container_id is None
    assert docker.stopped.count("llmbench-sglang") >= 2


def test_wait_health_uses_container_liveness_only_for_local_containers(monkeypatch):
    seen = []
    monkeypatch.setattr(
        "llmbench.backends.sglang.wait_health",
        lambda _url, _timeout, _headers, check_alive=None: seen.append(check_alive) or 2.5,
    )
    backend = _backend()
    assert backend.wait_health("http://x", 5.0) == 2.5
    assert seen[-1] is None  # externer Endpunkt: kein Docker-Lebenszeichen-Check
    backend.container_id = "CONTAINERID"
    monkeypatch.setattr(
        "llmbench.backends.sglang.docker_backend.check_container_alive", lambda name: name == "llmbench-sglang"
    )
    backend.wait_health("http://x", 5.0)
    assert callable(seen[-1]) and seen[-1]() is True


def test_additional_args_are_passed_through(docker, tmp_path: Path):
    _backend().begin_profile("/models/M", {"additional_args": ["--enable-metrics", "--seed", "1"]}, {}, tmp_path)
    assert docker.runs[0]["args"][-3:] == ["--enable-metrics", "--seed", "1"]
