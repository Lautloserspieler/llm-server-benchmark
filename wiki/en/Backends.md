[Deutsch](DE-Backends) | [English](EN-Backends)

---

# Backends

## llama.cpp

The reference backend uses:

- `llama-bench` for core measurements
- `llama-server` for endpoint, soak, and stress tests

Strengths:

- broad GGUF support
- CPU/GPU/hybrid execution
- reproducible local binaries
- well suited to hardware and quantization comparisons

## vLLM

vLLM runs in containers and is especially useful for OpenAI-compatible serving scenarios and high concurrency.

vLLM and llama.cpp results are not automatically directly comparable because schedulers, kernels, caches, and serving strategies differ.

## Ollama

Ollama is supported since 1.6.5 through Docker and its native `/api/generate` API.
CPU and GPU profiles are implemented. Hardware qualification is tracked separately
in the [v1.7.0 record](https://github.com/Lautloserspieler/llm-server-benchmark/blob/main/docs/validation/v1.7.0-qualification.md).

## TGI and SGLang

TGI was removed in v1.7.0 under [#167](https://github.com/Lautloserspieler/llm-server-benchmark/issues/167), including legacy support. The maintainer cited insufficient performance, reliability and maintainability. Existing `tools.backend: tgi` configurations are rejected; select llama.cpp, vLLM or Ollama and choose the matching model reference/profile. SGLang beta is planned for v1.8.0 and is not selectable yet. Historical TGI results remain readable. Previously downloaded Docker images and model volumes are left on disk; remove them explicitly with Docker if no longer needed.

## Build identity

Backend and build information is stored in the result. Reference comparisons should use the same build where possible.
