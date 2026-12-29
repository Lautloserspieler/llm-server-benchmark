# LLM Server Benchmark

[🇩🇪 Deutsch](README.de.md) | 🇬🇧 English

**Reproducible benchmarking for local LLM inference across llama.cpp and containerized server backends.**

[![Tests](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/tests.yml)
[![Security](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/security.yml/badge.svg)](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/security.yml)
[![Docker](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/docker-image.yml/badge.svg)](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/docker-image.yml)
[![OpenSSF Scorecard](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/scorecard.yml/badge.svg)](https://github.com/Lautloserspieler/llm-server-benchmark/actions/workflows/scorecard.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

LLM benchmark results are often reduced to a single number such as **84 tok/s**. That number is useful only when the surrounding conditions are known.

**LLM Server Benchmark** records the hardware, driver, backend, model files, quantization, benchmark settings, execution environment and telemetry together with the performance result. The goal is to make local LLM server comparisons **repeatable, inspectable and defensible**.

---

## Community & support

GitHub Discussions is the preferred place for community conversations:

- **Questions and troubleshooting:** use [Q&A](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/categories/q-a)
- **Benchmark results:** share and compare results in [Benchmark Results](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/categories/benchmark-results) and follow the [benchmark results template](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/84)
- **Ideas and early proposals:** use [Ideas](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/categories/ideas)
- **Hardware, OS, driver and CUDA topics:** use [Hardware & OS](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/categories/hardware-os)
- **Bugs and concrete feature requests:** open a GitHub Issue

Discussions are welcome in both **English and German**.

---

## Highlights

- Reproducible local LLM benchmarks instead of isolated tokens/s numbers
- Native **llama.cpp** benchmarking
- Containerized **vLLM** backend support
- NVIDIA GPU telemetry through NVML
- AMD GPU telemetry through `rocm-smi`
- CPU-only, GPU and hybrid benchmark profiles
- Prompt-processing and text-generation throughput
- Long-context benchmarks with populated KV cache
- Endpoint/load testing with TTFT and concurrency measurements
- Stress, soak, OOM, multi-tenant and quantization tests
- HTML, PDF, CSV and JSON reports
- Local sanitized [community JSON export](docs/community-export.md) with exact preview, batch isolation and offline validation
- Model, binary and configuration fingerprints
- Cross-machine comparison with strict reproducibility validation
- Windows, Linux and macOS launchers
- Docker image with SBOM, provenance and vulnerability scanning
- CI across Python 3.10–3.14 on Windows and Linux

---

## Why this project exists

A useful benchmark result should answer more than:

> How many tokens per second did the model generate?

It should also answer:

- Which exact CPU and GPU produced the result?
- Which driver and GPU runtime were active?
- Was CUDA, ROCm, Vulkan, Metal or CPU execution actually used?
- Which backend and backend build were tested?
- Which exact model files and quantization were used?
- Were both machines using identical benchmark settings?
- How much VRAM, power and temperature did the run reach?
- Was another process consuming GPU resources?
- How did performance change under long context or concurrent requests?
- Can somebody else reproduce the same measurement?

`llmbench` stores that evidence next to the benchmark output.

---

## Support matrix

### Inference backends

| Backend | Status | Execution | Notes |
| --- | --- | --- | --- |
| **llama.cpp** | ✅ Supported | Native | Reference backend using `llama-bench` and `llama-server` |
| **vLLM** | ✅ Supported | Docker | OpenAI-compatible serving backend |
| **Ollama** | ✅ Supported | Docker | Native API; CPU and GPU |
| **SGLang** | 🧪 Beta | Docker | OpenAI-compatible serving backend; unit/fake-server tested, hardware qualification (#206) pending |

These statuses describe implementation and maintenance scope. Hardware qualification
for v1.7.0 remains incomplete; see the [evidence and open acceptance items](docs/validation/v1.7.0-qualification.md).

### GPU telemetry

| Platform | Status | Telemetry source |
| --- | --- | --- |
| **NVIDIA** | ✅ Supported | NVML / `nvidia-ml-py`, `nvidia-smi` |
| **AMD** | ✅ Supported | `rocm-smi --json` |
| **Intel GPU** | ✅ Implemented; hardware qualification pending | `xpu-smi`; no real Intel trace in the qualification record |
| **Apple Silicon** | ✅ Benchmark execution | Platform llama.cpp build; telemetry is more limited |

See [ROADMAP.en.md](ROADMAP.en.md) for the current development plan.

---

## What llmbench measures

### Core inference

- prompt processing / input tokens per second
- text generation / output tokens per second
- long-context performance
- CPU-only, GPU and hybrid execution profiles
- repeated runs for variance measurement

### Interactive serving

- system throughput
- tokens/s per request
- TTFT P50 / P95
- request success rate
- configurable concurrency levels
- endpoint/server behavior under load

### Stress and capacity

- short and long soak tests
- thermal throttling indicators
- TTFT stress
- multi-tenant / two-model load
- KV-cache and context-limit/OOM testing
- quantization comparisons for the same base model

### Hardware telemetry

- CPU utilization
- RAM utilization
- GPU utilization
- VRAM usage
- GPU temperature
- NVIDIA power draw
- background/foreign GPU-process detection
- Linux CPU governor and power-profile capture

---

## Quick start

### Windows

Open **PowerShell** and clone the repository:

```powershell
git clone https://github.com/Lautloserspieler/llm-server-benchmark.git
cd llm-server-benchmark
```

Run the setup:

```powershell
.\setup.bat
```

The setup checks the required components and guides you through missing dependencies such as Python 3.10+, WSL2, Docker Desktop and GPU prerequisites. System-changing installations require confirmation unless automatic installation was explicitly enabled.

After setup, start the benchmark launcher:

```powershell
.\START_BENCHMARK.bat
```

The launcher then lets you choose the benchmark duration, hardware mode and other available options.

If script execution is restricted in your PowerShell environment, the `.bat` launchers can also be started from Command Prompt:

```cmd
setup.bat
START_BENCHMARK.bat
```

Language can be selected during setup or forced before starting:

```powershell
$env:LLMBENCH_LANG = "de"
# or
$env:LLMBENCH_LANG = "en"

.\setup.bat
```

### Linux

```bash
git clone https://github.com/Lautloserspieler/llm-server-benchmark.git
cd llm-server-benchmark

chmod +x setup.sh START_BENCHMARK.sh
./setup.sh
./START_BENCHMARK.sh
```

For native NVIDIA CUDA builds, install a working NVIDIA driver and CUDA Toolkit so that `nvcc` is available.

### macOS

```bash
git clone https://github.com/Lautloserspieler/llm-server-benchmark.git
cd llm-server-benchmark

chmod +x setup.sh START_BENCHMARK.sh
./setup.sh
./START_BENCHMARK.sh
```

Apple Silicon acceleration is provided by the platform llama.cpp build.

---

## TGI migration

TGI was removed in v1.7.0 under [#167](https://github.com/Lautloserspieler/llm-server-benchmark/issues/167), including legacy support. The maintainer cited insufficient performance, reliability and maintainability. Existing `tools.backend: tgi` configurations are rejected; select llama.cpp, vLLM, Ollama or SGLang (Beta) and choose the matching model reference/profile. Historical TGI results remain readable. Previously downloaded Docker images and model volumes are left on disk; remove them explicitly with Docker if no longer needed.

## Quick backend check

Run `SMOKE_ALL_BACKENDS.bat` on Windows or `bash SMOKE_ALL_BACKENDS.sh` on Linux. The launcher creates `.venv` and installs the project's Python dependencies if needed. The test checks llama.cpp, Ollama and vLLM sequentially. Terminal progress bars show completed backends and test phases; an elapsed timer keeps updating during model preparation and server startup. Redirected output and `--no-progress` use plain phase messages.

The default checks the three established backends: llama.cpp, Ollama and vLLM.

SGLang is now available as a selectable **Beta** backend (`tools.backend: sglang`, [#205](https://github.com/Lautloserspieler/llm-server-benchmark/issues/205)); real GPU hardware smoke/qualification ([#206](https://github.com/Lautloserspieler/llm-server-benchmark/issues/206)) is still pending.

Each backend goes through prerequisites, automatic installation/preparation, model preparation, server startup, health checking, short streaming text generation and cleanup. By default, llama.cpp and Ollama use an available GPU and fall back to CPU when no suitable GPU is detected. vLLM requires NVIDIA GPU support in Docker. `--device gpu` requires GPU execution; `--device cpu` selects CPU for llama.cpp/Ollama and skips vLLM. The results table shows the selected device. This is a functional check, not a comparable performance benchmark. It uses fixed small context/batch settings and does not inherit chat formatting or additional server arguments from benchmark settings. `benchmark.yaml` stays unchanged.

For llama.cpp, Gemma 3 1B Q4_K_M (about 0.8 GB) is downloaded to `models/` when needed. Ollama uses `gemma3:1b`; vLLM uses `Qwen/Qwen2.5-0.5B-Instruct`. Models remain cached. Missing backends are prepared automatically: llama.cpp uses the existing installer, and configured Docker images are pulled when needed. Setup messages and download progress appear during the setup phase. Network access and, where applicable, build tools are required. Installation failures are reported as `failed`, and testing continues with the other backends. `--no-install` disables preparation and skips missing installations. Missing Docker or GPU support is still reported as `skipped`. Existing benchmark containers remain untouched; smoke containers use unique names and are removed after testing. The local HTTP address in `endpoint.base_url` defaults to port 8080. If it is occupied, a free port is chosen automatically and recorded in the report. An explicit `--base-url` requires the specified port.

```bash
# Select backends and use a different port
bash SMOKE_ALL_BACKENDS.sh --backends ollama vllm --base-url http://127.0.0.1:18080

# Use an existing GGUF and adjust timeouts
python scripts/smoke_all_backends.py --backends llama_cpp --gguf /path/model.gguf --startup-timeout 900 --request-timeout 180

# CI: flag skipped backends as well
python scripts/smoke_all_backends.py --backends llama_cpp ollama vllm --no-install --strict --no-progress --output results/my-smoke
```

`--startup-timeout` controls server readiness and, for Ollama, each model pull request (default: 600 seconds). It is not an overall deadline for downloads or the entire run. `--request-timeout` limits the entire text generation request (default: 120 seconds). For vLLM, the smoke test sets `--gpu-memory-utilization 0.5`, `--enforce-eager` and at most one concurrent sequence. The small test therefore reserves 50% of total GPU memory by default. Override this with, for example, `--gpu-memory-utilization 0.35`; the fraction refers to total VRAM, not free VRAM. Even this reduced allocation must be free at startup. Readiness checks also monitor container state: an exited container is immediately reported with its exit code and log excerpt. Startup prints the unique container name and the matching `docker logs -f` command.

A results table summarizes status, duration and failure phase. `results/backend-smoke/report.json` is updated atomically after every backend and includes phase timings, log path, container name and separate cleanup errors. Server logs are stored alongside it, including logs captured before removing containers whose startup failed. Reusing an output directory replaces its report and logs for tested backends. Use separate `--output` directories for separate runs. Ctrl+C cleans up the active backend, saves an `aborted` result and ends the run.

Exit codes: `0` = at least one backend passed and none failed, `1` = failure (also partial skips with `--strict`), `2` = all backends skipped or invalid CLI arguments, `130` = user interruption.

## Manual Python installation

For development or manual CLI usage:

```bash
git clone https://github.com/Lautloserspieler/llm-server-benchmark.git
cd llm-server-benchmark

python -m venv .venv
```

Activate the environment:

**Windows**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

Install the project:

```bash
python -m pip install --upgrade pip
pip install -e .
```

Verify the installation:

```bash
llmbench --version
llmbench --help
```

---

## Typical workflow

A normal benchmark workflow looks like this:

```bash
# 1. Check configuration, tools, hardware and model paths
llmbench doctor --config benchmark.yaml

# 2. Detect local tools and models
llmbench bootstrap \
  --config benchmark.yaml \
  --root . \
  --llama-dir tools/llama.cpp \
  --models-dir models

# 3. Run a benchmark
llmbench run --config benchmark.yaml --hardware gpu --duration medium

# 4. Optionally include the stress suite
llmbench run --config benchmark.yaml --hardware gpu --duration medium --stress

# 5. Compare two systems
llmbench compare \
  "results/ServerA_..." \
  "results/ServerB_..." \
  --out comparison

# 6. Reject comparisons with incompatible benchmark conditions
llmbench compare \
  "results/ServerA_..." \
  "results/ServerB_..." \
  --strict
```

`llmbench compare` uses persisted `tokens_per_joule` and `wh_per_1k_tokens` values for energy-efficiency ranking when all compared systems used the same measurement scope and component coverage. Different scopes (for example GPU-only versus CPU package + GPU) are reported as non-comparable instead of being ranked. Legacy GPU-only Tokens/s-per-Watt values remain informational only.

---

## Benchmark configuration

Start from the supplied example:

```bash
cp benchmark.example.yaml benchmark.yaml
```

Important sections include:

```yaml
project:
  name: "LLM Server Benchmark"
  output_dir: "results"

tools:
  backend: "llama_cpp"

benchmark:
  repetitions: 5
  batch_size: 2048
  ubatch_size: 512
  flash_attention: auto
  prompt_tokens: [512, 4096, 8192]
  generation_tokens: [128, 512]
  context_depths: [0, 8192, 32768, 65536, 130000]

endpoint:
  enabled: false
  concurrency: [1, 2, 4, 8]

models:
  - name: "Example-Model"
    path: "models/example.gguf"
    profiles:
      - name: "Full-GPU"
        gpu_layers: -1
      - name: "CPU-Only"
        gpu_layers: 0
```

See [benchmark.example.yaml](benchmark.example.yaml) for the full configuration.

---

## Hardware modes

```bash
llmbench run --hardware cpu
llmbench run --hardware gpu
llmbench run --hardware both
```

You can also select a single model:

```bash
llmbench run --config benchmark.yaml --model "Gemma 3 1B"
```

And choose a duration preset:

```bash
llmbench run --duration short
llmbench run --duration medium
llmbench run --duration long
```

### Optional memory-bandwidth telemetry

Hardware snapshots now retain per-domain memory-bandwidth capability where a
provider can support it safely. NVIDIA keeps detected bus/clock inputs without
guessing a transfer-rate multiplier; AMD provider values remain explicitly tied
to the current memory clock; Apple theoretical values require an exact match in
the bundled official-source catalog.

To collect optional runtime observations, use:

```bash
llmbench run --collect-memory-bandwidth
```

On supported Apple Silicon hosts this starts an already-installed `mactop` sidecar
and stores its raw JSON trace with the run. It never installs software, never
blocks a benchmark when unavailable, and reports system/SoC traffic rather than
process-exclusive or universal "effective bandwidth".

---

## Full performance mode

Every `llmbench run` and `llmbench stress-*` switches the machine to full performance first, so results reflect the hardware and not a power-saving profile. This is on by default and **stays active after the run**.

| Platform | What is changed |
| --- | --- |
| **Linux** | power-profiles-daemon / tuned → `performance`, ACPI platform profile → `performance`, CPU governor and energy-performance-preference → `performance`, turbo/boost on, `scaling_max_freq` → hardware maximum, Intel RAPL power limits → maximum allowed, PCIe ASPM → `performance`, NVIDIA persistence mode on and power limit → `power.max_limit`, AMD GPU power cap → `power1_cap_max` and DPM level `high` |
| **Windows** | a dedicated `llmbench Volle Leistung` power plan (copy of *Ultimate Performance*, falling back to *High performance*) with 100 % min/max processor state, aggressive boost, no core parking, no PCIe ASPM, no standby; NVIDIA power limit → `power.max_limit` |

```bash
llmbench performance status   # was anything set by llmbench?
llmbench performance on       # full performance now, without a benchmark
llmbench performance off      # restore the exact previous settings
llmbench run --no-performance-mode   # leave power settings untouched for one run
```

Power limits and sysfs values need root (Linux, via `sudo`; asked once if needed) or an elevated shell (Windows). Anything that cannot be set is listed in the run output and in `summary.json` (`performance_mode`, `warnings`) — the benchmark still runs. The original values are stored in `.runtime/performance_state.json`, so `performance off` always restores the state from before llmbench touched it. Configure it in `benchmark.yaml`:

```yaml
performance:
  enabled: true
  restore_after_run: false   # true = restore after every run
  use_sudo: true
```

Firmware-level limits (BIOS/UEFI PL1/PL2, laptop EC limits, thermal limits) cannot be lifted from the OS.

## llama.cpp setup

Install or verify llama.cpp directly:

```bash
llmbench install-llama-cpp --root .
```

For reproducible machine-to-machine comparisons, pin the llama.cpp revision in:

```text
llama-cpp-version.txt
```

Example:

```text
b10456
```

Linux/macOS:

```bash
llmbench install-llama-cpp --root . --tag b10456
```

Windows PowerShell:

```powershell
$env:LLMBENCH_LLAMACPP_TAG = "b10456"
```

The actual build identity is recorded in the result metadata.

---

## NVIDIA / CUDA behavior

On NVIDIA systems, llmbench integrates with NVIDIA tooling instead of treating the GPU as an anonymous accelerator.

Collected information includes:

- GPU model
- driver version
- VRAM
- compute capability
- VBIOS
- power limit
- utilization
- temperature
- power draw
- compute processes

On Linux, llmbench can build llama.cpp automatically with `GGML_CUDA=ON` when `nvcc` is available.

Backend selection can be controlled explicitly:

```bash
export LLMBENCH_LLAMACPP_BUILD_BACKEND=auto
export LLMBENCH_LLAMACPP_BUILD_BACKEND=cuda
export LLMBENCH_LLAMACPP_BUILD_BACKEND=vulkan
export LLMBENCH_LLAMACPP_BUILD_BACKEND=cpu
```

On PowerShell:

```powershell
$env:LLMBENCH_LLAMACPP_BUILD_BACKEND = "cuda"
```

---

## vLLM backend

vLLM runs through Docker rather than as a native llmbench Python dependency.

Install:

```bash
llmbench install-backend --backend vllm
```

Remove:

```bash
llmbench uninstall-backend --backend vllm
```

Select it in the benchmark configuration:

```yaml
tools:
  backend: "vllm"
  vllm_image: "vllm/vllm-openai:latest"
```

A vLLM profile can then define options such as tensor parallelism and GPU memory utilization.

---

## Standard model suite

**The same models are offered on every backend** (llama.cpp, Ollama, vLLM). Results of different backends are only comparable when the same model was measured, so there is one shared catalog. Each model has the reference that fits the backend:

| Class | Model | Ollama | llama.cpp (GGUF) | vLLM (Hugging Face) |
| --- | --- | --- | --- | --- |
| small | Gemma 3 1B | `gemma3:1b` · Q4_K_M | `ggml-org/gemma-3-1b-it-GGUF` · Q4_K_M | `unsloth/gemma-3-1b-it` · bf16 |
| small | Granite 4.2 3B | `granite4.2:3b` · Q4_K_M | `ibm-granite/granite-4.2-3b-GGUF` · Q4_K_M | `ibm-granite/granite-4.2-3b` · bf16 |
| small | Qwen3 8B | `qwen3:8b` · Q4_K_M | `Qwen/Qwen3-8B-GGUF` · Q4_K_M | `Qwen/Qwen3-8B` · bf16 |
| small | Gemma 4 E4B | `gemma4:e4b-it-q4_K_M` · Q4_K_M | `bartowski/google_gemma-4-E4B-it-GGUF` · Q4_K_M | `google/gemma-4-E4B-it` · bf16 |
| mid | DeepSeek-R1 14B | `deepseek-r1:14b` · Q4_K_M | `bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF` · Q4_K_M | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` · bf16 |
| mid | GPT-OSS 20B | `gpt-oss:20b` · MXFP4 | `ggml-org/gpt-oss-20b-GGUF` · MXFP4 | `openai/gpt-oss-20b` · MXFP4 |
| mid | Mistral Small 3.2 24B | `mistral-small3.2:24b` · Q4_K_M | `bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF` · Q4_K_M | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` · bf16 |
| mid | Gemma 4 26B-A4B | `gemma4:26b-a4b-it-q4_K_M` · Q4_K_M | `bartowski/google_gemma-4-26B-A4B-it-GGUF` · Q4_K_M | `google/gemma-4-26B-A4B-it` · bf16 |
| mid | Granite 4.2 30B | `granite4.2:30b-q4_K_M` · Q4_K_M | `ibm-granite/granite-4.2-30b-GGUF` · Q4_K_M | `ibm-granite/granite-4.2-30b` · bf16 |
| heavy | Qwen3.8 27B | `qwen3.8:27b` · Q4_K_M | `bartowski/Qwen3.8-27B-GGUF` · Q4_K_M | `Qwen/Qwen3.8-27B` · bf16 |
| heavy | Qwen4 35B-A3B | `qwen4:35b-a3b-q4_K_M` · Q4_K_M | `ggml-org/Qwen4-35B-A3B-GGUF` · Q4_K_M | `Qwen/Qwen4-35B-A3B` · bf16 |
| heavy | DeepSeek-R1 70B | `deepseek-r1:70b` · Q4_K_M | `bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF` · Q4_K_M | `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` · bf16 |
| heavy | GPT-OSS 120B | `gpt-oss:120b` · MXFP4 | `ggml-org/gpt-oss-120b-GGUF` · MXFP4 | `openai/gpt-oss-120b` · MXFP4 |
| extreme | Qwen3 235B | `qwen3:235b` · Q4_K_M | `unsloth/Qwen3-235B-A22B-GGUF` · Q4_K_M | `Qwen/Qwen3-235B-A22B` · bf16 |

The model keeps the **same display name on every backend**, so `llmbench compare` lines the runs up. The weights are not byte-identical across backends (GGUF and Ollama are quantized, vLLM loads the original weights); `doctor` and `compare` warn about that. Models outside the catalog still work, with a warning that they cannot be compared across backends. The older llama.cpp-only models (Qwen3.5-9B, Gemma-4-12B-IT, GLM-4.7-Flash, Qwen3.5-122B-A10B, Mistral-Small-4-119B-2603, DeepSeek-V4-Flash-0731) stay selectable as "legacy" but are not part of the standard selection.

The Hugging Face repositories and GGUF file names were checked against the Hub (2026-12-15). A reference that is not checked is marked "(unverified)" in the menus. Re-check everything with `python scripts/verify_model_catalog.py` (needs network access).

Normal users choose models in the terminal UI during `setup.bat` / `setup.sh`. **A / All standard models** selects everything except Extreme. Extreme must be selected explicitly, so a very large download is never started accidentally.

Setup downloads the selected llama.cpp, Ollama and vLLM models immediately.
vLLM uses the same persistent Hugging Face cache as the later benchmark, reusing
existing files and resuming interrupted downloads. Gemma 3 1B uses the public
`unsloth/gemma-3-1b-it` repository without an access approval; the Gemma licence still applies.
For custom gated models, the Hugging Face account must first obtain access.
An existing login (`hf auth login`) or `HF_TOKEN` is reused for downloading and
starting vLLM; the token is not written to `benchmark.yaml`. Failed downloads
make setup fail instead of reporting success. Bootstrap no longer adds unselected
GGUF files when starting container backends.

The underlying `llmbench download --suite ...` CLI remains available for automation
and advanced/manual use, but it is not the normal setup path.

Split GGUF files are treated as one logical model. Partial shard sets are rejected as incomplete.

---

## Stress commands

```bash
llmbench stress-ttft --config benchmark.yaml
llmbench stress-multitenant --config benchmark.yaml
llmbench stress-oom --config benchmark.yaml
llmbench stress-quant --config benchmark.yaml
```

`stress-quant` compares different quantizations only when they belong to the same base model.

---

## Reproducibility

Every run records the information required to validate whether two benchmark results are actually comparable.

| Evidence | Purpose |
| --- | --- |
| `config_fingerprint` | Hash of result-relevant benchmark settings |
| `config` | Full configuration used for the run |
| `tools.llama_bench.binary.sha256` | Hash of the exact llama-bench binary |
| `tools.llama_cpp_build_ids` | llama.cpp build identity |
| `llmbench_version` | Benchmark framework version |
| `models[].model.sha256` | Exact model or combined GGUF shard fingerprint |
| hardware metadata | CPU, RAM, GPU, driver and execution environment |

When reproducibility matters, use:

```bash
llmbench compare run-a run-b --strict
```

The command exits with status code `1` when incompatible conditions are detected.

---

## Result structure

A run produces a self-contained result directory similar to:

```text
results/
  SERVERNAME_YYYYMMDD-HHMMSSZ/
    hardware.json
    summary.json
    summary.partial.json
    benchmarks.csv
    report.pdf
    report.html

    MODEL/
      PROFILE/
        raw_prompt.json
        raw_generation.json
        raw_long_context.json

      endpoint/
        endpoint_load.json
        llama-server.log

    stress/
      index.json
      ttft/
      multitenant/
      oom/
      quant/
```

The raw files preserve commands, stdout/stderr and telemetry. `summary.json` contains the aggregated data used for reports and comparisons.

### Result schema v3 and provenance

New runs write `summary.json` with `schema_version: 3`. The reference fields keep their
JSON value together with evidence: profile `gpu_layers` (unit `layers`), detected CPU
`physical_cores` (unit `cores`), and llama.cpp `avg_ts` (unit `tokens/s`). `source` is one
of `requested`, `defaulted`, `detected`, `calculated`, `measured`, or `verified`. A missing
source is explicit through `status: unknown` or `unavailable` and a reason; `null` never
stands for zero or false. Optional `evidence.method`, `reference`, and `provider` describe
how a value was obtained without assigning a confidence score.

llmbench continues to read v2 results unchanged and renders their missing provenance as
unknown. Results from future schema versions are rejected with an update-required error.
HTML/PDF include a compact provenance table and `benchmarks.csv` retains scalar metrics while
adding `configured_gpu_layers`, `gpu_layers_source`, and `avg_ts_source` columns.
Those two `*_source` columns use a source identifier when known and `unknown` or
`unavailable` when the explicit state applies.

### Effective KV-cache configuration

For local `llama.cpp` and vLLM runs, new profile results also contain an optional
`kv_cache` object. It records only runtime-confirmed or deterministic calculated
values, such as effective per-sequence context, K/V dtype, allocation/capacity,
prefix caching, memory budget, runtime version, and cache residency. Each common
field is a v3 envelope with its own source or explicit `unknown`/`unavailable`
state; requested YAML/CLI values are never copied in as effective values.

Runtime support is deliberately partial and version-dependent. A vLLM
`cache_dtype=auto`, CPU model offload, or an automatic Flash Attention selector
does not prove a resolved KV-cache dtype, host residency, or attention backend.
Conflicting direct observations remain visible as `unknown` with sanitized
diagnostic evidence, and an unavailable parser/metrics endpoint never fails an
otherwise valid benchmark. Terminal, HTML, PDF, and CSV expose the comparable
common core; backend-specific details, when present, remain JSON-only.

The shipped native details are intentionally narrower than the common core:
llama.cpp retains `build_number` alongside the canonical `build_commit` runtime
version; vLLM retains `gpu_kv_cache_size_tokens` and
`executor_gpu_memory_budget_fraction`. The latter is an executor-wide
configuration budget shared by weights, activations, and KV cache, not KV-only
memory usage; neither native vLLM value is a cross-backend capacity comparison.
Observed per-device total VRAM telemetry remains separate and unchanged.

`llmbench bootstrap` records the profiles it creates with a private, value-bound
marker, so their `gpu_layers` values are emitted as `defaulted`; a value explicitly
written in YAML remains `requested`. When auto-tuning selects a positive, finite
measurement, its final `gpu_layers` value is `calculated` with the selected TPS and
successful-candidate count. A tuning fallback without a successful measurement remains
`unknown` rather than claiming calculated provenance.

An envelope is intentionally self-contained:

```json
"avg_ts": {
  "value": 80.5,
  "unit": "tokens/s",
  "source": "measured",
  "evidence": {"method": "benchmark_measurement"}
}
```

Standard methods are `user_configuration`, `configuration_default`,
`hardware_introspection`, `backend_runtime_introspection`, `backend_log_parsing`,
`model_metadata`, `derived_calculation`, `benchmark_measurement`, and
`experimental_validation`; custom methods use `custom:vendor/procedure`. The v3 backend
descriptor is `{ "id", "name"?, "config" }`; it identifies the selected benchmark backend,
not the implementation behind an external endpoint. `requested` is an explicit YAML setting,
while a proven supplied preset is `defaulted`; llmbench does not infer either from matching
values or profile names.

### Verified context capability

Long-context results now expose an explicit capability summary per profile. A context depth
counts as verified only when both prompt processing and text generation completed at that
populated depth. The highest completed depth becomes `maximum_verified_context` with
`source: verified` and `evidence.method: experimental_validation` in schema v3.

The capability block also retains the requested depths, completed depths, the first failed
depth when known, the limiting status, and a context-depth performance table. Capacity
failures are shown as OOM/capacity boundaries, timeouts remain distinct, and an incomplete
depth never raises the verified maximum. HTML, PDF, and terminal reports show the same
boundary and the available prefill/decode throughput values.

Example:

```json
"context_capability": {
  "maximum_verified_context": {
    "value": 131072,
    "unit": "tokens",
    "source": "verified",
    "evidence": {"method": "experimental_validation"}
  },
  "first_failed_context": 262144,
  "limit_status": "skipped_capacity"
}
```

---

## Reports

llmbench generates several output formats so results can be inspected by both humans and automation:

- **HTML** — interactive/readable report
- **PDF** — portable benchmark report
- **CSV** — tabular analysis
- **JSON** — full machine-readable result data
- **Terminal output** — quick local overview

---

## Docker image

The project includes a CUDA-enabled Docker image containing llmbench and the pinned llama.cpp runtime.

The CI pipeline:

- builds the image
- smoke-tests it without requiring a GPU
- verifies the included llama.cpp binaries
- scans HIGH and CRITICAL vulnerabilities with Trivy
- publishes SBOM metadata
- publishes build provenance
- pushes approved builds to GHCR

See [docs/DOCKER.en.md](docs/DOCKER.en.md) for usage details.

---

## Development

Install development dependencies:

```bash
pip install -e ".[dev]"
```

Run the main local checks:

```bash
ruff check .
mypy llmbench
pytest -q
```

Coverage:

```bash
pytest --cov=llmbench --cov-report=term-missing
```

Build the Python package:

```bash
python -m build
```

Runtime tests run on Ubuntu and Windows with Python **3.10, 3.12, and 3.14**.
mypy runs on both systems with Python 3.12. The coverage gates require at least
75% overall coverage and 85% branch coverage in the selected critical modules.

Additional CI checks include CodeQL, dependency review, `pip-audit`, packaging tests, coverage, Docker smoke tests and container vulnerability scanning.

See [CONTRIBUTING.en.md](CONTRIBUTING.en.md) before opening a pull request.

---

## Security

Please do **not** publish suspected vulnerabilities as normal public issues.

See [SECURITY.md](SECURITY.md) for responsible-disclosure instructions.

The repository also uses:

- CodeQL
- GitHub Dependency Review
- `pip-audit`
- Trivy container scanning
- OpenSSF Scorecard
- Dependabot
- SHA-pinned GitHub Actions

---

## Documentation

| Document | Purpose |
| --- | --- |
| [Wiki](https://github.com/Lautloserspieler/llm-server-benchmark/wiki) | Bilingual German/English user guide, methodology, model suite, troubleshooting and result interpretation |
| [CONTRIBUTING.en.md](CONTRIBUTING.en.md) | Development setup, architecture and contribution rules |
| [ROADMAP.en.md](ROADMAP.en.md) | Backend, telemetry and feature roadmap |
| [CHANGELOG.en.md](CHANGELOG.en.md) | Released changes |
| [docs/DOCKER.en.md](docs/DOCKER.en.md) | Docker usage |
| [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) | Release validation checklist |
| [SECURITY.md](SECURITY.md) | Vulnerability reporting |

---

## Project scope

This project is **not an official MLPerf submission runner**.

It is an independent open-source framework focused on reproducible benchmarking of local LLM inference servers and hardware.

---

## Contributing

Contributions are welcome.

Good contribution areas include:

- new benchmark backends
- additional telemetry providers
- test coverage
- platform compatibility
- report improvements
- reproducibility checks
- documentation

Please read [CONTRIBUTING.en.md](CONTRIBUTING.en.md) before submitting a pull request.

---

## License

Released under the [MIT License](LICENSE).
