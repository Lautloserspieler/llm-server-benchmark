from __future__ import annotations

import subprocess

import pytest

from llmbench import docker_backend, vllm_setup


@pytest.fixture
def downloads(monkeypatch):
    calls = []
    monkeypatch.setattr(vllm_setup.backend_setup, "ensure_backend", lambda *_a, **_k: {
        "image": "fixture-image", "volume": "fixture-cache",
    })
    monkeypatch.setattr(vllm_setup, "huggingface_environment", lambda: {"HF_TOKEN": "hf-fixture"})
    monkeypatch.setattr(docker_backend, "run_container", lambda *a, **kw: calls.append(("run", a, kw)))
    monkeypatch.setattr(docker_backend, "exec_container_live", lambda *a, **kw: calls.append(("exec", a, kw)))
    monkeypatch.setattr(docker_backend, "stop_container", lambda name: calls.append(("stop", name)))
    return calls


def test_prefetch_uses_runtime_volume_without_loading_gpu(tmp_path, downloads):
    local = tmp_path / "models" / "local"
    local.mkdir(parents=True)
    selected = vllm_setup.pull_selected_models(tmp_path, ["org/first", "models/local", "org/second", "org/first"])
    assert selected == ["org/first", "org/second"]
    run = downloads[0]
    assert run[2]["gpu"] is False
    assert run[2]["volumes"] == {"fixture-cache": vllm_setup.HF_CACHE_MOUNT}
    assert run[2]["extra_args"] == ["--entrypoint", "python3"]
    assert run[2]["forward_env"] == {"HF_TOKEN": "hf-fixture"}
    assert [call[1][1][-1] for call in downloads if call[0] == "exec"] == selected
    assert downloads[-1] == ("stop", run[1][0])


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_download_failures_cleanup_and_do_not_report_setup_success(tmp_path, downloads, monkeypatch, failure):
    attempted = []

    def download(_name, argv, **_kwargs):
        attempted.append(argv[-1])
        if argv[-1] == "org/gated":
            raise failure("fixture failure")

    monkeypatch.setattr(docker_backend, "exec_container_live", download)
    expected = RuntimeError if failure is RuntimeError else KeyboardInterrupt
    with pytest.raises(expected) as caught:
        vllm_setup.pull_selected_models(tmp_path, ["org/gated", "org/public"])
    assert downloads[-1][0] == "stop"
    if failure is RuntimeError:
        assert attempted == ["org/gated", "org/public"]
        assert "HF_TOKEN" in str(caught.value)


def test_only_local_selections_do_not_start_a_container(tmp_path, downloads):
    assert vllm_setup.pull_selected_models(tmp_path, [str(tmp_path)]) == []
    assert downloads == []


def test_custom_image_and_start_failure_cleanup(tmp_path, downloads, monkeypatch):
    images = []

    def ensure(_name, _root, image, **_kwargs):
        images.append(image)
        return {"image": image}

    monkeypatch.setattr(vllm_setup.backend_setup, "ensure_backend", ensure)
    monkeypatch.setattr(docker_backend, "run_container", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("start failed")))
    with pytest.raises(RuntimeError, match="start failed"):
        vllm_setup.pull_selected_models(tmp_path, ["org/model"], image="custom-image")
    assert images == ["custom-image"]
    assert downloads[-1][0] == "stop"


def test_forwarded_token_is_not_in_docker_argv_or_logs(monkeypatch):
    captured = {}
    logs = []
    monkeypatch.setattr(docker_backend, "_require_docker", lambda: "docker")
    monkeypatch.setenv("HF_TOKEN", "original-host-token")

    def run(argv, **kwargs):
        captured.update(argv=argv, env=kwargs["env"])
        return subprocess.CompletedProcess(argv, 0, "container-id", "")

    monkeypatch.setattr(docker_backend.subprocess, "run", run)
    docker_backend.run_container("fixture", "image", [], forward_env={"HF_TOKEN": "forwarded-fixture"}, log=logs.append)
    assert captured["env"]["HF_TOKEN"] == "forwarded-fixture"
    assert "forwarded-fixture" not in " ".join(captured["argv"])
    assert "forwarded-fixture" not in "\n".join(logs)
    assert docker_backend.os.environ["HF_TOKEN"] == "original-host-token"
