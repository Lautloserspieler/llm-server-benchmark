from llmbench.provenance import condition_rows

BENCH = {"repetitions": 2, "batch_size": 2048, "ubatch_size": 512,
         "flash_attention": "auto", "cache_type_k": "f16", "cache_type_v": "f16"}


def _labels(summary):
    return [label for label, _ in condition_rows(summary)]


def test_ollama_conditions_do_not_show_llama_cpp_settings():
    summary = {
        "backend": "ollama", "config_fingerprint": "abc", "llmbench_version": "1.6.0",
        "config": {"benchmark": BENCH},
        "tools": {"ollama": {"image": "ollama/ollama:latest", "digest": "sha256:" + "a" * 64}},
    }
    labels = _labels(summary)
    assert "Flash Attention" not in labels
    assert "Batch / UBatch" not in labels
    assert "llama.cpp-Build" not in labels
    rows = dict(condition_rows(summary))
    assert rows["Container-Image"] == "ollama/ollama:latest"
    assert rows["Wiederholungen"] == "2"


def test_llama_cpp_conditions_keep_engine_settings():
    summary = {"backend": "llama_cpp", "config": {"benchmark": BENCH}, "tools": {}}
    labels = _labels(summary)
    assert {"Flash Attention", "Batch / UBatch", "KV-Cache K/V", "llama.cpp-Build"} <= set(labels)


def test_condition_rows_include_gpu_driver_and_cuda():
    from llmbench.provenance import condition_rows

    summary = {
        "backend": "llama_cpp",
        "hardware": {
            "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5090", "driver_version": "580.65", "compute_cap": "12.0"}],
            "cuda": {"driver_cuda_version": "13.0", "nvcc_version": "13.0.88"},
        },
    }
    rows = dict(condition_rows(summary))
    assert "RTX 5090" in rows["GPU 0"] and "580.65" in rows["GPU 0"] and "sm_120" in rows["GPU 0"]
    assert rows["CUDA (Treiber)"] == "13.0"
    assert rows["CUDA-Toolkit (nvcc)"] == "13.0.88"


def test_cuda_versions_parse(monkeypatch):
    from types import SimpleNamespace

    from llmbench import hardware

    def fake(cmd, **_kwargs):
        if cmd[0] == "nvidia-smi":
            return SimpleNamespace(returncode=0, stdout="| NVIDIA-SMI 580.65  Driver Version: 580.65  CUDA Version: 13.0 |")
        return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.0, V13.0.88")

    monkeypatch.setattr(hardware, "run_capture", fake)
    monkeypatch.setattr(hardware, "_find_nvcc", lambda: "/usr/local/cuda/bin/nvcc")
    assert hardware._cuda_versions() == {"driver_cuda_version": "13.0", "nvcc_version": "13.0.88"}


def test_cuda_version_found_with_spaced_label(monkeypatch):
    from types import SimpleNamespace

    from llmbench import hardware

    def fake(cmd, **_kwargs):
        if cmd == ["nvidia-smi"]:
            return SimpleNamespace(returncode=0, stdout="no version here")
        if cmd == ["nvidia-smi", "-q"]:
            return SimpleNamespace(returncode=0, stdout="CUDA Version                              : 13.1")
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(hardware, "run_capture", fake)
    monkeypatch.setattr(hardware, "_find_nvcc", lambda: None)
    assert hardware._cuda_versions() == {"driver_cuda_version": "13.1"}
