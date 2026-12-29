# Changelog

[🇩🇪 Deutsch](CHANGELOG.md) | 🇬🇧 English

## Unreleased

### CI: Temporary `pip-audit` exception for unfixed Pillow CVE

- `docker-image.yml`, `security.yml`, and `release.yml` temporarily pass `--ignore-vuln CVE-2026-137940` for `pillow 13.0.0` (pulled transitively via `reportlab`) while no patched Pillow release is available on PyPI (`llmbench` never calls `PIL.ImageMath`).

### SGLang backend in Beta (#205, #167)

- `sglang` is now selectable in `backend_setup.SUPPORTED_BACKENDS`, `config.VALID_BACKENDS` (`tools.backend: sglang`, `tools.sglang_image` pinned by tag + `@sha256`), and interactive setup (`backend_select`, `backend_model_select`, `model_catalog`, `vllm_setup.pull_selected_models`).
- `SglangBackend.capabilities` enables the fake-HTTP-server-verified Beta capabilities (`endpoint`, `streaming`, `concurrency`, `long_context`, `oom_probe`), while `kv_cache_observation`, `quantization`, and `multi_model` remain `False`.
- `doctor`, `runner._tool_info`, `provenance`, `context_capability`, the `community-export` contract (including JSON schemas), and bilingual documentation (`README*`, `ROADMAP*`, `docs/architecture/backends*`) support `sglang` in Beta; physical GPU hardware qualification (#206) remains open.

### Load profiles, token calibration, SLO/Goodput & reports (#196–#199, #201)

- `EndpointConfig` / `SloConfig` and `llmbench run` now support `--load-mode` (`closed_loop`, `constant_rate`, `poisson`, `trace_replay`), `--arrival-rates`, `--trace-path`, `--tokenizer-path`, `--slo-ttft-ms`, `--slo-tpot-ms`, `--slo-e2e-s`, `--slo-success-rate`, and `--seed`.
- `http_bench.one_completion_async` captures monotonic request timestamps (`sent_at`, `first_byte_at`, `first_token_at`, `last_token_at`, `completed_at`, `error_at`, optional `token_times`); `endpoint.py` and `http_bench.py` wire in `load_scheduler`, `trace_replay` (with manifest, fault injection, and bounded memory), `request_metrics.summarize` (TTFT/TPOT/E2E P50/P95/P99, SLOs, Request/Token Goodput, warmup exclusion), and `token_calibration`.
- HTML, PDF, terminal reports, `endpoint_load.csv`, and `compare.py` surface traffic profiles, Goodput, calibration state, and generator saturation (`generator_saturated`), and refuse to rank non-comparable or saturated endpoint runs.
- `test_huggingface_adapter_counts_with_a_local_file` now mocks `importlib.metadata.version` for the `"unknown"` fallback when `tokenizers` is installed locally.

### Documentation: Apple Silicon confirmation

- The fixes for #145 (doctor) and #146 (community export), shipped with #182, were tested and confirmed on physical hardware by [enmanuelmag](https://github.com/enmanuelmag) (Apple M4 Pro, Metal, llmbench 1.7.1, [Discussion #144](https://github.com/Lautloserspieler/llm-server-benchmark/discussions/144)). The wiki (Hardware Telemetry) records what this covers: detection and export. GPU telemetry on Apple Silicon remains unverified.

### Setup: restart the Docker daemon only when needed

- `setup.sh` (Docker mode, Linux) rewrote `/etc/docker/daemon.json` and restarted the Docker daemon on every run, even when the NVIDIA runtime was already registered. Without `live-restore` that stops running containers. `nvidia-ctk runtime configure` and the restart now only run when `docker info` does not list the `nvidia` runtime.

## 1.7.1 — 2026-12-16

### Archive extraction without the Python 3.14 warning

- `safe_extract_tar` now calls `tarfile.extract` with `filter="data"` (in addition to its own validation; Python 3.14 uses it by default anyway). The `DeprecationWarning` seen in CI on Python 3.12+ goes away. Older patch releases without the parameter keep the previous call.

### Smoke test: Docker notice and calmer output

- `SMOKE_ALL_BACKENDS` now reports right at the start when Docker is unreachable and Ollama/vLLM will be skipped, instead of only after the model download.
- Downloading the test model no longer writes one tqdm line per update to the terminal; a message is shown instead while the animated display keeps counting elapsed time.
- `setup.sh`, `START_BENCHMARK.sh` and `SMOKE_ALL_BACKENDS.sh` are now marked executable in the repository; no `chmod +x` is needed after cloning.

### CI with hash-pinned dependencies

- CI now installs development dependencies from `requirements-dev.txt` with `--require-hashes` (resolved universally for Python 3.10 to 3.14 and all platforms) and then the project with `--no-deps`. This addresses the Scorecard Pinned-Dependencies findings in the workflows; Dependabot keeps the file current. End-user setup scripts (`setup.sh`, `START_BENCHMARK.sh`) are deliberately unchanged.

### Code scanning tidy-up

- CodeQL findings fixed without behaviour changes: `wall` in the soak test is initialised up front, abstract methods use `raise NotImplementedError` instead of `...`, empty `except` blocks are commented, duplicate test imports, re-exports in `community/policy.py` via `__all__`, and implicit string concatenation in the scorecard report parenthesised.

### llama.cpp b12969

- The pinned llama.cpp build moves from b12230 to b12969 (2026-12-03). Only from this build on does llama.cpp know the Qwen4 tokenizer (`model: qwen4`, #33626). Results measured with b12230 are not directly comparable with new runs; the build ID is listed in the test-conditions section.

### Findings from the 5090 run

- A model the llama.cpp build cannot read (e.g. unknown tokenizer for Qwen4) is no longer reported as a capacity limit in GPU-overload mode; it is a failure with the real message.
- Source builds report the release number (e.g. b12230) instead of build number 1 from the shallow clone.
- The driver CUDA version is also looked up via `nvidia-smi -q`.

### System details in the test-conditions section

- The test-conditions section now lists GPU, driver, compute capability, CUDA (driver) and CUDA toolkit (nvcc) in the terminal, HTML and PDF reports so runs on different systems can be compared.

### llama.cpp source build without the web UI

- The llama.cpp source build failed on the server with "UI: missing required asset(s)" because the pre-built web UI from the Hugging Face bucket did not match the source version; the installer then fell back to Vulkan. The benchmark only uses the HTTP API of `llama-server`, so the installer now builds with `-DLLAMA_USE_PREBUILT_UI=OFF` without an embedded web UI and removes half-extracted UI files of earlier runs.

### Fixes after the server run (RTX 5090)

- Download display: the shown size and speed were twice the real values (Qwen4 35B-A3B: 65.7 GB instead of 32.9 GB). The Xet downloader creates a second bar "Reconstructing (incomplete total...)" that is only renamed at the end; it is now hidden from the start and no longer counted. The download itself was not affected.
- llama.cpp CUDA build: when nvcc exists only under `/usr/local/cuda/bin` (not on PATH), the installer now passes the compiler via `-DCMAKE_CUDA_COMPILER`. Previously CMake failed with "No CMAKE_CUDA_COMPILER could be found" and the installer fell back to Vulkan.

### Model catalog updated

- New in the shared catalog (on llama.cpp, Ollama and vLLM): Gemma 4 E4B (small), Gemma 4 26B-A4B and Granite 4.2 30B (mid), Qwen4 35B-A3B (heavy, GGUF in three parts). The Ollama tags are pinned to Q4_K_M so the precision matches llama.cpp.
- Hugging Face repositories and GGUF files of all catalog entries were checked against the Hub on 2026-12-15; the Ollama tags of the new models against the Ollama library.
- Existing catalog IDs and display names are unchanged, so older results stay comparable. Selecting "A" (all standard models) therefore downloads about 68 GiB more.

### Report hints after a real-world run

- VRAM overflow is reported per model (model size, VRAM, hint about shared memory) and marked as `vram_overflow` in the result. Previously the hint was lost for the second model because the runner removed identical warnings across models.
- The foreign GPU process warning ignores overlay, tray and peripheral helpers (e.g. NVIDIA Overlay, Logitech G HUB, AlienFX). On Windows nvidia-smi lists them as GPU users although they cause no measurable load.
- The fingerprint line in the preflight explains that the value depends on test length and hardware selection and that the value in the report applies to the actual run.
- The KV cache table hides unavailable fields (terminal and HTML).
- The "soak test skipped" message appears once per run instead of per model.

### Progress display and download output (#209)

- Rebuilt the status line during a benchmark: `[6/18]`, overall bar with percentage, a readable phase instead of the raw llama-bench message (`Measurement 9/12 · Run 1/10`), elapsed time, remaining time and telemetry. On a narrow terminal CPU, temperature and power are dropped first; remaining time and bar stay. An ASCII bar is used when the terminal cannot show Unicode.
- More accurate remaining time: every open test is estimated with the duration of its own test kind (previously the kind of the running test was applied to all open tests). Recent results weigh more, because later models are usually larger and slower.
- Ctrl+C during a run ends the llama-bench process, removes the status line and reports the abort with exit code 130 instead of a stack trace.
- Model download: exactly one bar per model with model name, percentage, size, speed and remaining time. The duplicate helper bars of huggingface_hub (`Reconstruction complete`, `Fetching N files`) are hidden, the bar disappears after the model and no longer overlaps the text lines. One completion line per model with size, duration and speed, and an `[n/N]` counter only for models that really need downloading. Without a terminal only the text lines are printed. The download itself is unchanged; all new texts are bilingual (DE/EN).

### SGLang: streaming, telemetry and context probe (#204)

- `SglangBackend.probe_context` uses the generic HTTP probe with failure classification (context exceeded, out of memory, server error, connection), as vLLM does. Streaming (SSE with time to first token and server-side token counts) and resource telemetry of the container process come from the shared HTTP benchmark path.
- New tests run against a real local OpenAI-compatible fake server (no Docker, no GPU): streaming run, bearer header, server error, telemetry with and without a PID, context probe. `llmbench/backends/sglang.py` is now in `CRITICAL_MODULES`.
- SGLang stays a non-selectable preview with no reported capabilities until terminal UI, reports and hardware validation (#205) follow.

### Trace replay and fault injection (#199)

- New module `llmbench/trace_replay.py`: replays JSONL traces (`offset_s`, optional `input_tokens`, `output_tokens`, `id`) at their stored times and in stored order. The trace is read line by line; memory depends only on concurrency and queue size, not on trace length (tested with a simulated 100,000-request trace). The replay manifest (SHA-256, count, duration, token totals) serves as provenance.
- Every scheduled request ends in exactly one outcome (`completed`, an error kind, `cancelled` or `missed`); `all_accounted` checks the sum. Load-generator overload (missed arrivals, waiting for client slots, a late dispatcher) is flagged as `generator_saturated` and never counted as an engine error; the deviation from the stored times is checked against `tolerance_s` (default 0.05 s).
- Deterministic fault injection (`FaultPlan`, seed required): HTTP 429/503, timeout, cancellation, stalled stream and dropped connection. `stop` cancels running, queued and not-yet-started requests.
- Not yet wired into runner, CLI or reports.

### Deterministic load scheduler (#198)

- New module `llmbench/load_scheduler.py`: closed-loop concurrency, constant arrival rate and Poisson arrivals with a mandatory seed (`random.Random(seed)`; the same seed yields the same plan). The seed and all parameters are recorded as provenance. Timestamps (`scheduled_at`, `sent_at`, `completed_at`, `error_at`) use the field names of `request_metrics.RequestTrace`.
- Bounded queue and concurrency with backpressure; missed arrivals are reported instead of swallowed. Load-generator overload (`client_concurrency_limit`, `dispatcher_late`, `arrivals_missed`) is flagged as `generator_saturated` and never counted as an engine failure.
- Not yet wired into runner, CLI or reports; tests run deterministically on a virtual clock.

### SGLang backend skeleton (#203)

- New module `llmbench/backends/sglang.py` (preview): container lifecycle, model mount, health check and OpenAI-compatible load test, modeled on the vLLM backend. The image is pinned by tag and digest (`lmsysorg/sglang`); launch flags come from the SGLang documentation and are not yet verified on hardware.
- `backend setup`/`remove` know SGLang internally (container `llmbench-sglang`, volume `llmbench-sglang-cache`). The backend is deliberately not selectable yet (not in `SUPPORTED_BACKENDS`/`VALID_BACKENDS`) and reports no capabilities until validated on hardware.

### Token calibration (#197)

- New module `llmbench/token_calibration.py`: requested, locally counted and server-consumed input tokens are stored separately, with tokenizer source/version and a state of `exact`, `truncated`, `mismatch` or `unverified` plus a machine-readable reason. Server-side truncation is detected and never reported as verified; non-model-specific counters (such as the reference counter) never reach `exact`. Missing, malformed or oversized input yields a typed status instead of invented values.
- Optional adapters with no new mandatory dependency and no online lookup: a local `tokenizer.json` (extra `pip install -e ".[calibration]"`) and the `/tokenize` endpoint of a running llama.cpp server. Deterministic fixtures (English, German, code, multilingual, special tokens) and `fit_text_to_tokens` for targets such as 512/4096/8192. Not yet wired into the runner, CLI or reports.

### Request level: latency, SLO and Goodput (#196)

- New module `llmbench/request_metrics.py` (computation only, no network/GPU): per-request TTFT, TPOT, ITL and E2E, P50/P95/P99, per-workload SLO checks, and Request and Token Goodput alongside total throughput. Values that cannot be derived are `None` with a reason (`unavailable`), never 0. If a configured threshold cannot be checked the request is `unverifiable` rather than passing. Retries count once (last attempt), warmup is excluded. Not yet wired into the runner, CLI or reports.

### Additional commits (original titles)

- fix(archive): tarfile-Extraktion mit filter="data" (Python-3.14-Warnung) (#227) (3c00180)
- fix(smoke): Docker-Hinweis vorab, ruhiger Modell-Download, Start-Skripte ausfuehrbar (#226) (cb7830b)
- ci: install dev dependencies with pinned hashes (#225) (46e46d3)
- chore: CodeQL-Hinweise ohne Verhaltensaenderung aufraeumen (#224) (f4fdcee)
- chore: llama.cpp-Pin auf b12969 (Qwen4-Tokenizer) (#222) (dd4cceb)
- fix: Ladefehler durch unbekannten Tokenizer nicht als Kapazitaet melden, Release-Nummer als Build-ID, CUDA-Version per nvidia-smi -q (#221) (6f335c1)
- feat(report): GPU, Treiber, Compute Capability und CUDA-Versionen im Nachweis der Testbedingungen (#220) (1af61db)
- fix(setup): llama.cpp-Source-Build ohne vorgebaute Web-UI (#219) (f7c6ace)
- fix(setup): doppelt gezaehlte Download-Bytes, nvcc ausserhalb des PATH beim CUDA-Build (#218) (eb00adf)
- feat(models): Modellkatalog aktualisiert (Gemma 4, Granite 4.2 30B, Qwen4 35B-A3B) (#216) (df724c8)
- fix(report): VRAM-Ueberlauf je Modell, weniger Fehlalarme bei GPU-Fremdprozessen, schlankere Hinweise (#215) (41f5dda)
- feat(ui): Statuszeile, Restzeit, Strg+C-Abbruch und Download-Leiste pro Modell (#209) (#214) (773b8f4)
- feat(backends): SGLang Kontext-Probe und Fake-Server-Tests fuer Streaming und Telemetrie (#204) (#213) (785da5c)
- feat(benchmark): Trace-Replay mit Fehlerinjektion und begrenztem Speicher (#199) (#212) (2977ac9)
- feat(benchmark): deterministischer Lastplaner (#198) (#211) (c90433c)
- feat(backends): SGLang-Backend-Skelett als nicht waehlbare Vorschau (#203) (#210) (017a013)
- feat: token calibration records and optional tokenizer adapters (#197) (#208) (684d085)
- feat: add request-level metrics core for latency, SLO and Goodput (#196) (#207) (399fd8e)
- docs: update ROADMAP to released v1.7.0 (#195) (e8ad9ba)
- test: update pinned action SHAs after Dependabot bumps (#194) (f784ad5)
- build(deps): bump actions/setup-python from 5.6.0 to 7.1.0 (#142) (5ccae7f)
- build(deps): bump actions/upload-artifact from 4.6.2 to 7.0.2 (#188) (8825546)
- build(deps): bump the actions-minor-patch group across 1 directory with 6 updates (#187) (719186a)
- chore: propose llama_cpp b12230 reference (#180) (a81f4ad)

## 1.7.0 — 2026-12-14

### Hardware follow-up and release qualification scope

- The user limited the test to at most four hours and explicitly allowed early termination: stopped after two stable 15-minute windows, with 31 minutes 5 seconds of load, 3165 successful CPU/CUDA requests without token truncation, ten start/stop cycles per profile and five independent native CUDA reference runs. All 22 owned servers were removed; JSON v2/v3, CSV and DE/EN HTML/PDF were validated.
- Sanitized evidence: `docs/validation/2026-12-14-qualification.json`. No four-hour or eight-hour completion is claimed. This Windows run does not extend physical Linux, Ollama/vLLM or AMD/Intel qualification. Telemetry covers the shared GPU component including desktop activity, not wall power or isolated per-profile energy.
- Docker incorporates #192: unpinned llama.cpp web-UI downloads are disabled during the CUDA build.

### Additional v1.7.0 fixes (#121–#124)

- HTTP OOM stress accepts only positive integer, verified token counts as proven capacity; `actual_unverified` takes precedence even with a numeric value.
- Telemetry: AMD devices keep their slots through reordered CLI output, missing cards and timeouts. CompositeProvider maps by provider and local device ID, reserves discovered devices before the first sample, and never mutates upstream samples. An unavailable NVML sensor no longer erases independent readings. NaN/Inf, boolean and negative sensor values remain unavailable; invalid power values break energy integration.
- CLI help and descriptions honor the DE/EN language selection throughout. CI checks all 21 subcommands in both languages, including clean Windows/Linux wheel installations.
- Soak cleanup stops the monitor after errors or cancellation and attempts both server stops independently. Aborted runs preserve `raw_soak.json` with status, requested/actual duration and telemetry; cleanup failures prevent success. A short test remains distinct from eight-hour evidence.

### TGI removal (#167)

TGI was removed in v1.7.0 under [#167](https://github.com/Lautloserspieler/llm-server-benchmark/issues/167), including legacy support. The maintainer cited insufficient performance, reliability and maintainability. Existing `tools.backend: tgi` configurations are rejected; select llama.cpp, vLLM or Ollama and choose the matching model reference/profile. SGLang beta is planned for v1.8.0 and is not selectable yet. Historical TGI results remain readable. Previously downloaded Docker images and model volumes are left on disk; remove them explicitly with Docker if no longer needed.

### Download selected models during setup

- Gemma 3 1B now uses the public BF16 repository `unsloth/gemma-3-1b-it` for vLLM without Hugging Face access approval; the Gemma licence still applies.
- `select-models --prepare` now downloads selected vLLM models into the persistent runtime cache, with visible progress and cleanup of the separate download container. Failed downloads prevent a false setup success; cached files remain available for retries.
- Existing Hugging Face authentication is reused for downloading and starting vLLM without writing tokens into configuration or command lines. Gated models still require the user to accept their licence.
- Bootstrap no longer adds unselected GGUF files for container backends, preserving the explicit model selection.

### Local stabilization for 1.7.0 (#121–#124)

- HTTP context tests verify a depth only when server-reported input and output counts meet the target in every repetition. Missing usage, failed repetitions and shorter prompts remain unverified; legacy HTTP rows without evidence no longer verify context. Rows retain minimum observed token counts.
- Ollama and vLLM clean up owned containers after Ctrl+C during profile startup or failures before returning an endpoint handle. Unavailable logs no longer prevent cleanup; profile startup errors retain a stable category.
- OOM stress accepts explicit 1024-token stages, times the entire startup phase including model preparation, and retains the largest actual consumed context. The automatic context sweep is unchanged.
- The Windows installer test for absent NVIDIA hardware also isolates `nvidia-smi`, preventing a real host driver from bypassing the simulated case. Regression tests and local evidence are recorded in `docs/validation/2026-11-29-local.md`; outstanding hardware/soak acceptance remains separate.
- Repeated smoke cycles retain individual server logs. Port selection also detects reachable Docker Desktop/WSL forwarders that a native bind check can miss. Documentation checks exclude generated runtime environments and evidence directories.
- Shell scripts are checked out with LF on Windows as well, preserving Linux/Docker execution. Cancelled asynchronous OOM startup waits for its worker and cleans up handles created late or after failed model preparation.

### CI maintenance and manual releases

- Dependabot groups minor/patch updates. Watchers support backend selection and renewed proposals after closed PRs. Action pins and token spelling are consistent.
- Coverage, CodeQL, Trivy and Scorecard reports are retained as artifacts; published SBOMs are exported by image digest. Scheduled Security runs check every category.
- New manual release workflow with dry-run, synchronized version sources, bilingual changelogs, release PRs and explicit Docker/Test dispatches after tagging. See `docs/maintenance/release-automation.en.md`.

### Qualification preflight for 1.7.0

- New read-only `scripts/qualification_preflight.py` for llama.cpp, Ollama and vLLM: tool/GGUF availability, observed CUDA devices, Docker engine, project installation state, and exact local image digests. No backends are installed, models loaded, or benchmarks started.
- Unique output directories preserve previous evidence and record prerequisites/blockers. Even a ready preflight reports hardware qualification as `not_run`; CPU vLLM is explicitly not applicable. Added documentation, German/English messages and regression tests; mypy checks the script on both CI platforms.

### Reconciled release and support status

- README, roadmap, architecture documentation and wiki identify Ollama and Intel telemetry as implemented, TGI as removed in v1.7.0, and SGLang as the planned replacement without an available adapter. Historical phases are labeled accordingly; the CI matrix reflects Python 3.10/3.12/3.14 and mypy on Linux/Windows with Python 3.12.
- The bilingual 1.7.0 qualification protocol separates current CI/test evidence from historical hardware measurements, reconciles open issues with #167, and identifies remaining Ollama, CUDA/Windows, repeat-run and soak evidence. Release checklists and smoke examples explicitly select the active backends; GitHub issue state is unchanged.

### Portable type checking and isolated development environment

- CI additionally runs mypy on Windows while preserving the existing Linux check name. The dev extra now includes PyYAML type definitions.
- Linux affinity and Windows administrator APIs are resolved dynamically. Explicit checks of optional timeout, thread, and concurrency values retain existing fallbacks without type suppressions.
- CONTRIBUTING documents direct calls using the isolated Windows interpreter and a dependency check. Regression tests cover missing platform APIs and empty numeric overrides.

### Local stabilization: community export, doctor and update watcher

- Community export (#146): llama.cpp build commits and bounded runtime development versions retain their provenance. Fingerprints are produced and checked using the same normalized setting types; integer input such as `delay_seconds: 0` no longer blocks export. Existing valid exports remain compatible; previously invalid exports must be regenerated from the summary.
- Doctor (#145): An empty NVIDIA/AMD/Intel device list no longer implies CPU-only execution. Detected Apple Silicon unified-memory domains are identified with their source without claiming effective GPU offloading or dedicated VRAM. New messages are available in German and English.
- Ollama update watcher: Tests and documentation may use shared version constants; only authoritative backend defaults must contain the old reference. All required references are checked before writing; other versions and longer tags remain unchanged.

### No silent Vulkan instead of CUDA

- The "Test conditions" block shows the GPU API (`cuda`, `vulkan`, ...) that llama.cpp really uses according to `--list-devices`. With an NVIDIA GPU and a Vulkan/CPU build the run warns (Vulkan is much slower there in practice) and stores the warning in the result.
- Requesting CUDA with a Vulkan/CPU build is now an error before any measurement instead of a Vulkan run. New: `llmbench install-llama-cpp --backend auto|cuda|vulkan|cpu`; the installer stores the requested next to the installed build type and states clearly what is running after the installation.
- The backend smoke test shows the GPU API (e.g. `GPU (cuda)`) and aborts when CUDA was requested but no CUDA device is present.

### v1.7.0 quality gates (issues #120 to #123)

- Type checking: the mypy ignore baseline is gone entirely (all 71 modules are checked), as are the per-file Ruff ignores. The coverage gate rises from 45% to 75% (measured: 81%, with branch coverage); critical calculation/probe modules must reach at least 85% branch coverage (`scripts/check_module_coverage.py`). New Windows CLI smoke test with a clean wheel install.
- The backend install state is written atomically; an interrupted pull leaves no half-written state. Failed asset downloads (network/proxy) now report an understandable error with a proxy hint and remove partial files.
- Telemetry: the AMD provider no longer invents zero values for missing sensors. If one vendor provider fails in a sampling round, the devices of the other vendors keep their position. Results contain `units`, `sampling` (interval, jitter, sampler overhead) and per-GPU `sample_completeness`. Power integration no longer bridges gaps longer than ten sampling intervals (at least 10 s).
- Smoke test: `--cycles N` repeats start/stop per backend. New qualification protocol `docs/validation/v1.7.0-qualification.md` separates what the test suite proves from the evidence that needs real hardware. On an RTX 5070 under Linux the start/stop cycles (Ollama, vLLM, llama.cpp), NVIDIA telemetry, the Ollama context test and the llama.cpp soak are recorded; the current outstanding hardware and soak evidence is listed in the qualification record.
- The soak test is skipped with a clear message for backends without `multi_model` (Ollama, vLLM) and no longer counted, instead of failing with "llama-server wurde nicht bereit". On an RTX 5070 the soak failed with Ollama and ran with llama.cpp.
- Tests: Ollama context stages 1024/4096/8192 (exact, insufficient and truncated consumption), error paths for missing Docker, missing NVIDIA runtime, CPU-only Ollama, proxy/download failures and interrupted setup.

### Security hardening for v1.7.0

- TAR/ZIP archives are validated before extraction; staging protects existing installations when archives are rejected.
- Credentials are redacted from public configuration, JSON persistence, command lines and exported logs, including argument arrays and quoted Authorization headers. Configuration writes are atomic.
- Release-watch jobs separate read and write permissions; actions and default images are pinned to commit SHAs or digests. Wiki publishing retains its temporary authentication until push.
- Local Docker builds use a separate build tag and persist the selected image for subsequent starts. Installer downloads and security regression tests have been extended.
- Hardening documentation records manual repository rules and outstanding hardware/runner acceptance checks.


### Automatic GPU smoke test for all backends

- The launcher installs missing backends, prefers available GPUs and displays progress, phase timings and a compact results table. Explicit controls cover CPU mode, strict evaluation and installation.
- Isolated smoke containers, automatic port selection, immediate crash detection, preserved logs and atomic partial reports improve failure handling and interruption/cleanup.
- Small vLLM smoke profiles bound memory and warmup. Normal benchmark profiles remain unchanged. OpenAI requests include the configured model name.
- Field-tested on an RTX 5070: llama.cpp, Ollama and vLLM passed startup, health, generation and cleanup in one sequential run. Expanded regression tests and German/English documentation.
- AMD telemetry ignores valid JSON without an object structure instead of crashing on malformed CLI output.


- Ollama context probe: `truncate: false` and `shift: false` prevent silent prompt truncation on current servers. A real GPU test with Ollama 0.40.9 otherwise reduced 4,173 input tokens to 514 at `num_ctx=1024`, incorrectly reporting success.

### Review fixes (stress, probe, telemetry, datasets)

- OOM stress test: if `start_server` fails after `docker run`, the container is now cleaned up; `failure_category` is omitted on success; `startup_failed`/`probe_error` are constants.
- HTTP probe: `oom` only matches as a word or `oom-kill`/`OOMKilled` (not in `bloom`/`room`), generic `CUDA error` no longer counts as OOM, HTTP 404 with a model marker is classified before the OOM check. Missing token counts are flagged `actual_unverified` and never counted towards `max_stable_prompt_tokens` (llama.cpp legacy behaviour unchanged); the Ollama truncation check no longer fails on tokenizer deviations above 512 tokens.
- Intel/NVIDIA telemetry: a failed device keeps its position (all values `null`) instead of being skipped; Intel uses only the core temperature and a 3 s `xpu-smi` timeout.
- Dataset manifest: the aggregate hash over `files[]` is verified, `reference()` carries `verified`; stricter path checks (NUL, `:`, reserved Windows names); `infer_task_view` ignores non-dict items.
- Model references: shared rule for `runner._model_meta` and stress tests; relative local paths are checked against the config directory instead of the CWD.
- Local review: HTTP probes reject missing/incomplete generations and invalid token counts; dataset manifests with Windows path separators also verify on Linux. Corrected Ruff and mypy errors.

### Intel GPU telemetry (Phase E)

- New `IntelProvider` reads utilization, VRAM, temperature and power draw via `xpu-smi` (detection through `xpu-smi discovery -j`, one `xpu-smi stats -d <id> -j` call per GPU). Metrics that are not reported stay empty (`null`) instead of `0`; `compute_pids` stays empty. `CompositeProvider` combines Intel with NVIDIA/AMD where present; telemetry source `xpu_smi`.

### Multimodal groundwork (additive, text path unchanged)

- New package `llmbench/tasks/`: `TaskAdapter`/`RuntimeAdapter`, `TaskId` enum, workload registry, and `TextGenerationTask` as a thin description of the existing text path (`runner.py` unchanged).
- Dataset manifest (`DatasetManifest`, `load_dataset_manifest`) with source, version, license, SHA-256, and sample selection, plus error classes and hash verification.
- Schema v3 accepts optional `task`, `workload`, and `dataset` fields; older v3 results without them remain readable unchanged. No universal score; missing values are never stored as 0.
- Architecture documents (`docs/architecture/`) and roadmap updated.

### Stress tests for vLLM and Ollama

- New generic HTTP context/OOM probe (`llmbench/backends/http_probe.py`): vLLM and Ollama now
  truthfully declare `oom_probe` as supported. Failures get a `failure_category` (`out_of_memory`,
  `context_exceeded`, `context_truncated`, `timeout`, `connection_error`, ...). Ollama prompts silently
  truncated to `num_ctx` do not count as passed.
- OOM stress: server start runs in a worker thread (fixes "event loop is already running" with Ollama), a
  failing probe still produces an `oom.json`, and runtime model references (`llama3.2:3b`, `org/model`) are
  no longer resolved to file paths (also in the TTFT stress test).
- `quantization` and `multi_model` stay unsupported for these backends (`backend_capability_missing`, exit
  code 2); rationale in `docs/architecture/backends.md`.
- Tests against a local fake HTTP server (`tests/test_http_probe.py`): vLLM/Ollama responses, OOM,
  validation, timeout, dropped-connection, cancellation, and cleanup cases plus vLLM health and start/stop.
  Not yet validated against real GPU/Docker runs.

### Additional commits (original titles)

- fix: stabilize v1.7 model setup and context qualification (3539ddf)
- ci: streamline workflows and add reviewed manual release automation (#186) (5e82f86)
- feat: offer the same models on every backend (shared model catalog) (#175) (a547984)
- feat: add read-only hardware qualification preflight (#185) (cc38cb0)
- docs: reconcile backend support and v1.7 release readiness (#184) (f7dd888)
- fix: make type checks portable across Windows and Linux (#183) (58a3230)
- fix: stabilize community exports, Apple diagnostics and Ollama updates (#182) (3861145)
- feat: never run Vulkan silently instead of CUDA on NVIDIA (#174) (d53d101)
- docs: record that TGI is being discontinued (#167) (#173) (30b8337)
- feat: v1.7.0 quality gates, probe/telemetry hardening, qualification protocol (#172) (439097a)
- ci(security): migrate pinned CodeQL Action v3 to v4.39.2 (#171) (ca593cc)
- ci(security): make OpenSSF Scorecard findings actionable (#170) (69ee26d)
- fix: harden security for v1.7.0 (#168) (8afe717)
- feat: automate GPU backend smoke tests with progress and safe startup (#166) (09f8f57)
- feat: automatically download Gemma 3 1B for llama.cpp smoke test (#164) (79035c6)
- fix: prepare smoke test dependencies and skip missing GGUF (#163) (876912a)
- docs: start Linux backend smoke check with bash (#162) (e9a57ba)
- feat: one-command smoke test for all backends (#161) (0d11282)
- chore: propose vllm v0.32.0 reference (#159) (6ec185e)
- chore: propose llama_cpp b12052 reference (#160) (db6c4fa)
- fix: detect llama.cpp numbered builds in release watch (#157) (c7f36e5)
- feat: weekly release watch for llama.cpp, vLLM and TGI (#156) (181bbaf)
- feat: select TTFT concurrency levels before stress run (#155) (c5d2ef6)
- fix: keep CPU/GPU selection in Ollama stress tests (#154) (0e7d3f8)
- chore: propose Ollama 0.40.13 reference (#153) (9c50286)
- Improve readability of Ollama release review PRs (#152) (f538aa0)
- Automate weekly Ollama release review (#150) (4823984)
- Pin the Ollama reference image and document updates (#121) (#149) (fd9e72a)
- fix: distinguish HTTP validation errors from context failures (#121) (#148) (21659ec)
- fix: avoid verifying ambiguous Ollama context probes (#121) (#147) (e67c472)
- chore: introduce versioned GitHub issue label palette (#141) (b7df22d)
- feat: Intel telemetry, HTTP stress probes and multimodal groundwork (#115) (f1d37cf)
- chore(release): prepare 1.6.5 with stable Ollama backend (#114) (7fa0412)
- fix: Docker pull progress, llama.cpp release pin and public report defaults (#113) (5089d7c)
- fix(windows): allow Ollama with CPU-only Docker and honor saved setup (#112) (249a88d)
- docs: mark TGI and Ollama as Beta pending extensive testing (#111) (57eadac)
- Ollama-Berichte: Serverzeiten, Prefill/Decode, ruhigere Prozesswarnung, PDF-Layout (#110) (6a70da4)
- Fix: Ollama-Messung sendet Modellname und Optionen, bessere Diagnose (#109) (ac6c23b)
- Fix: Ollama-Modellreferenzen nicht mehr zu Dateipfaden umschreiben (#108) (c802e8c)
- feat: download selected Ollama models during setup (#107) (84ca20d)
- ci: skip Docker image build for Python-only PRs (#106) (43accea)
- feat: add curated Ollama model selection (#105) (1253fd9)
- fix: simplify setup and choose backend before runtime install (#104) (2112e80)
- fix: select backend before backend-specific models (#103) (a1ce720)
- fix: expose backend selection in setup and benchmark launchers (#102) (1fe00d6)
- feat: Phase 3 Ollama backend integration (#101) (05d8b7e)
- feat: Phase 2 TGI backend integration (#100) (6d201b5)
- feat: Phase 1 backend capabilities and stress decoupling (#99) (c083f8c)
- docs: define Phase 0 architecture contracts (#98) (3f97e44)

## 1.6.5

Ollama is now a stable backend (CPU and GPU). TGI ships as beta and is planned to become stable in 1.7.0.

### Setup and reporting fixes (AMD/Windows field test)

- Stream Docker image pull and extraction output for Ollama, TGI and vLLM so setup never appears idle while Docker is working.
- Pin llama.cpp to `b11748` and reject a cached executable when its recorded version differs from the requested release on both Windows and Linux.
- Replace the legacy company-specific project name in the example configuration and bootstrap defaults. Omit the redundant default project label from terminal, HTML and PDF reports, while retaining user-defined project names.


### Backend selection in setup and benchmark launch

- `setup.bat` / `setup.sh` continue into host orchestration in the default mode and offer
  Ollama, TGI, and vLLM for installation and selection after Docker is ready.
- `START_BENCHMARK.bat` / `START_BENCHMARK.sh` let users choose among already installed
  backends before each run; `--choose-only` avoids new download prompts.
- The complete llmbench-in-Docker execution path is now reserved for explicit
  `LLMBENCH_EXECUTION_MODE=docker`. Default `auto` mode orchestrates backend containers
  from the host so Ollama/TGI/vLLM can run correctly.


### TGI backend (Phase C)

- New `tgi` backend: `TgiBackend` runs `ghcr.io/huggingface/text-generation-inference` as a
  Docker container and measures prompt processing, text generation, and long context via the
  OpenAI-compatible `/v1/completions` endpoint.
- `TgiBackend` is registered in the backend factory (`llmbench/backends/__init__.py`), project
  config (`tools.backend: tgi`, `tools.tgi_image`), the setup image catalog, and the runner
  alongside `VllmBackend`.
- Supports the base capabilities `endpoint`, `streaming`, `concurrency`, and `long_context`.
  KV-cache observation, OOM probing, and local quantization comparison are not yet implemented
  for TGI.
- Added tests and updated documentation (`docs/architecture/backends.en.md`,
  `docs/architecture/backends.md`, `ROADMAP.en.md`, `ROADMAP.md`).


### Ollama backend (Phase 3)

- New `ollama` backend: `OllamaBackend` runs `ollama/ollama` as a Docker container and
  benchmarks through the native `/api/generate` API.
- Existing Ollama model names are reused from the persistent `/root/.ollama` volume; missing
  library models are pulled automatically before the benchmark.
- Local GGUFs are imported through Ollama's current blob/create API. Split GGUF sets are
  validated and uploaded shard by shard; import errors are surfaced instead of being ignored.
- `profile.ollama_num_ctx` and `profile.ollama_num_gpu` are forwarded to the native request.
  CPU profiles do not request the NVIDIA container runtime.
- Prompt, generation, long-context, endpoint-load, and quality-gate paths share the same
  `ollama_native` request dialect and keep benchmark prompts raw to avoid template changes.
- Community export, setup/install/remove flows, tests, and backend documentation now include
  Ollama alongside llama.cpp, vLLM, and TGI.

## 1.6.0

### Phase 1: backend capabilities and stress-test decoupling

- New immutable `BackendCapabilities` describe optional adapter features such as endpoint
  serving, concurrency, long context, KV-cache observation, OOM probing, quantization
  comparison, and multi-model operation.
- TTFT, OOM, quantization, and multi-tenant stress tests now use the central backend factory
  instead of directly constructing `LlamaCppBackend` or calling `run_llama_bench`.
- Unsupported stress workloads are recorded as `skipped` with
  `reason: backend_capability_missing`, required/missing capabilities, and exit code 2
  instead of being treated as benchmark failures.
- The TTFT/concurrency stress workload can therefore run through the existing vLLM adapter.
  OOM probing, local quantization comparison, and multi-model stress remain explicitly
  disabled for vLLM until reliable adapter implementations exist.
- The llama.cpp-specific context probe using `/tokenize` and `/completion` now lives in
  the backend instead of the generic OOM stress module.
- Regression tests cover the capability matrix, structured unsupported skips, and the
  backend-independent TTFT path.

### Community export: local, privacy-aware sharing

- New `llmbench community-export` command creates validated, sanitized JSON artifacts from existing benchmark summaries entirely locally; nothing is uploaded automatically.
- `community-export --preview` displays the exact export candidate before writing, and `community-validate` checks exported files offline against the bundled schema.
- Optional nicknames, selectable hardware/energy fields, model identities, safe errors, and isolated batch processing prepare future community sharing.


### Compare: measured energy efficiency

- `llmbench compare` now ranks energy efficiency from the persisted
  `tokens_per_joule` and `wh_per_1k_tokens` telemetry metrics instead of deriving a
  new GPU-only Tokens/s-per-Watt value.
- Comparison preserves measurement scope and component coverage. Different energy scopes
  are marked non-comparable and are excluded from the efficiency score.
- Legacy GPU-only Tokens/s/W values remain visible for older result files as informational
  data but no longer affect the aggregate score.
- HTML, PDF, `comparison.json`, and the new `comparison_efficiency.csv` expose
  Tokens/Joule, Wh/1k tokens, and measured-component energy where available.

### System telemetry: reporting complete

- Terminal, HTML, and PDF reports now expose CPU utilization, frequency, temperature,
  package power and CPU energy together with GPU power, temperature, and energy.
- Measured CPU/GPU components are shown under the explicit `measured_components` scope
  with coverage, average/peak power, and energy, and are never labelled as wall power.
- Prompt and generation tests show Tokens/Joule and Wh/1k tokens where available;
  missing sensors are reported as unavailable rather than zero.

### Effective KV-cache introspection

- Schema-v3 results now retain a provenance-aware effective KV-cache configuration
  per benchmark profile. Requested settings remain separate.
- llama.cpp and vLLM collect only explicit runtime, log, or metric observations;
  missing or conflicting values remain visible as unknown/unavailable and never
  fail an otherwise valid benchmark.
- Terminal, HTML, PDF, and CSV show the comparable KV-cache core while
  backend-specific details remain in the JSON artifact.
- llama.cpp uses `build_commit` as the common runtime version and retains
  `build_number` as a native detail. vLLM retains native cache tokens and its
  executor-wide GPU memory budget only as details, not comparable KV capacity or
  KV memory usage; total-device VRAM telemetry is unchanged.

### System telemetry: energy and efficiency

- CPU energy uses available RAPL/powercap energy counters directly where
  possible; GPU energy is integrated from measured power and real sample
  timestamps.
- CPU and GPU energy are combined under the explicit `measured_components`
  scope and are never presented as whole-system wall power.
- Prompt and generation benchmarks can expose conservative Tokens/Joule and
  Wh/1k-token efficiency metrics when both energy and workload are known.
  Long-context runs intentionally make no efficiency claim yet.
- Schema v3 preserves provenance and measurement scope for the new energy and
  efficiency values; unavailable sensors remain unavailable rather than zero.

### Memory-bandwidth characterization

- Schema-v3 hardware artifacts now represent memory domains separately from GPUs,
  with explicit GB/s provenance and unknown/unavailable states.
- Apple Silicon may match a small bundled catalog of official specifications;
  NVIDIA retains safe NVML bus/clock inputs without guessing a data-rate formula,
  and AMD SMI values are labelled as current-clock provider operating ceilings.
- `llmbench run --collect-memory-bandwidth` optionally records an installed
  `mactop` Apple system-DRAM trace. The observation is experimental, non-blocking,
  and never reported as process-exclusive effective bandwidth.
- Thanks to @enmanuelmag for the roadmap and design review.

### Result schema v3 provenance

- New result artifacts use schema version 3 and preserve evidence for requested, defaulted,
  detected, calculated, measured, and verified values. The initial migration covers configured
  GPU layers, detected physical CPU cores, and measured llama.cpp throughput.
- Readers, reports, comparison, and CSV export remain compatible with schema v2 results.
  HTML/PDF now include a compact provenance section and CSV has scalar provenance columns.
- Thanks to @enmanuelmag for the provenance roadmap and review direction.

### Verified context capability and depth curve

- Long-context results now derive a per-profile `maximum_verified_context` only from depths
  where prompt processing and text generation both completed.
- Schema v3 records that maximum with `source: verified`, unit `tokens`, and
  `experimental_validation` evidence.
- The normalized capability data retains requested/completed depths, the first failed depth,
  capacity/OOM versus timeout boundaries, and the available prefill/decode curve.
- HTML, PDF, and terminal reports show the verified maximum and context-depth table.

### Ubuntu reference run: CPU isolation, capacity status, and long-context recovery

- CPU-only llama.cpp profiles now enforce `device none` in addition to `gpu_layers: 0`.
  Current builds also disable operation offload so CUDA builds cannot silently move prompt
  operations onto the GPU.
- Expected VRAM limits during the combined soak test are stored as `skipped_capacity`
  instead of a generic error. This especially applies to full-GPU profiles whose weights
  already do not fit into detected VRAM during preflight.
- If a long-context run fails only at a later context stage, all previously completed
  prompt/generation pairs are preserved. The run is stored as `partial` and records the
  context stage that was not reached and any detected capacity boundary.
- The same now applies to a **benchmark timeout**: fully completed context stages are
  recovered from llama-bench JSON that was already written, while a half-finished next
  stage is discarded. The limiting reason remains visible as `limit_status: timeout`.
- The default OOM/context stress ladder now extends to 393,216 tokens (384K). Existing
  configurations that still use the unchanged legacy default ending around 130K are
  migrated automatically, while explicitly customized `oom_contexts` lists are preserved.
- If `stress-quant` cannot find two quantizations of the same base model, the test is now
  reported as `skipped` (exit code 2) instead of failed. A structured `quant.json` is still
  written with reason `no_matching_quantizations`, while real quant benchmark failures
  continue to return an error.
- Terminal, HTML, PDF, CSV, and comparison outputs understand the new partial/capacity
  states and continue to show valid partial results.
- Regression tests reproduce cases observed in the Ubuntu/RTX-5090 reference run:
  CPU prompt offload despite `-ngl 0`, a VRAM boundary in the soak test, and Qwen3.8-27B
  completing measurements through 131K before failing at 262K.
- Docker CI now uses a daily-changing cache key for the runtime security layer. This avoids
  reusing a stale BuildKit cache for `apt-get upgrade` after Ubuntu security updates while
  still keeping the expensive llama.cpp CUDA build cacheable.

### GitHub Wiki as a bilingual user manual

- Versioned Wiki sources are separated into `wiki/de/` and `wiki/en/`; all user pages
  are available in German and English.
- `Home.md` acts as the language selector. Every page links directly to its counterpart.
- `_Sidebar.md` and `_Footer.md` provide navigation for both languages.
- The `Publish Wiki` workflow verifies that each German page has an English counterpart
  and publishes the sources as flat `DE-*` and `EN-*` pages in the GitHub Wiki.
- A completely empty Wiki is intentionally handled with an informational message only.
  After the initial Home page exists, the workflow can be started manually and then keeps
  the Wiki synchronized automatically when source pages change.
- The README links to the Wiki as the bilingual user manual.

### Hugging Face download recognizes completed GGUFs correctly

- Fix: the Rich/tqdm bridge now implements `set_description_str`, which current
  `huggingface_hub` calls after completed Xet downloads.
- A GGUF file that has already been fully written locally is re-detected after a late
  progress/finalization error instead of incorrectly being treated as a failed download.
- Regression tests reproduce the observed case: file completely written, followed by a
  progress callback failure.

### Standard model suite updated for 2026

- The setup terminal UI now also shows DeepSeek-V4-Flash-0731 as `[EXTREME]`. It can be
  selected explicitly by model number; `A = All standard models` intentionally remains
  limited to the six normal reference models and never starts the extreme download.
- Quick Start, Installation, and Model Suite pages in the DE/EN Wiki now describe the
  normal flow correctly through `START_BENCHMARK.bat` / `START_BENCHMARK.sh` and the
  terminal UI for duration, hardware, and additional stress tests. Direct CLI commands are
  documented as advanced use.
- Replaces the old reference suite with current models: Qwen3.5-9B, Gemma-4-12B-IT,
  Qwen3.8-27B, GLM-4.7-Flash, Qwen3.5-122B-A10B, and Mistral-Small-4-119B-2603.
- GLM-4.7-Flash replaces Qwen3.5-35B-A3B in the mid slot so the standard suite is not too
  concentrated on a single model family. Old saved selections are automatically migrated
  from Qwen3.5-35B-A3B to GLM-4.7-Flash.
- DeepSeek-V4-Flash-0731 is available as a separate `extreme` suite and intentionally is
  not part of `all`, preventing setup from unexpectedly downloading a roughly 145-GiB
  model.
- Uses the available 4-bit reference quantization for each model: Q4_K_M for most models,
  UD-Q4_K_M for Mistral 119B, and UD-Q4_K_XL for DeepSeek V4 Flash.
- The underlying `extreme` suite and CLI validation remain available for automation and
  advanced/manual use.

### Benchmark hardening: sustained load, CPU timeouts, and GPU overload

- The combined CPU/GPU soak test now divides available CPU threads 75/25 between the
  CPU-only and GPU servers by default to reduce oversubscription and CPU request timeouts
  observed in long runs.
- CPU and GPU benchmarks now have separate time limits; the long preset allows up to
  14,400 seconds for slow CPU-only runs.
- `gpu_overload` remains an explicit stress test. Expected loading, OOM, or timeout
  boundaries for intentionally oversized full-GPU models are reported as
  `skipped_capacity` instead of a generic benchmark failure.
- `summary.json` stores the hardware selection; normal GPU runs and `gpu_overload` runs
  are treated as different modes during comparison.
- CI fix: the new soak thread split satisfies Ruff/SIM108.

### Always full performance: power plans and power limits on Linux and Windows

- Before every `llmbench run` and `llmbench stress-*`, llmbench switches the machine
  to full performance and leaves it there by default. Linux handling covers
  power-profiles-daemon/tuned, ACPI platform profile, CPU governor,
  energy-performance-preference, turbo/boost, `scaling_max_freq`, Intel RAPL limits,
  PCIe ASPM, NVIDIA persistence mode and power limit, AMD GPU power cap, and DPM level.
  Windows uses a dedicated power plan based on Ultimate Performance (100% processor
  performance, aggressive boost, no core parking, no ASPM, no standby) plus the NVIDIA
  power limit.
- `llmbench performance on|off|status`; `off` restores the exact values that were active
  before llmbench changed them, stored in `.runtime/performance_state.json`.
- New `performance` configuration section (`enabled`, `restore_after_run`,
  `use_sudo`) and `--no-performance-mode`. Settings that cannot be changed without
  root/Administrator are reported in the output and `summary.json`.

### New llama.cpp builds: `--no-mmap` replaced by `--load-mode`

- Fix: current llama.cpp builds no longer recognize `--no-mmap`/`--mlock` and use
  `-lm/--load-mode` instead. CPU-only profiles therefore caused `llama-server` to fail
  with `error: invalid argument: --no-mmap` in soak, endpoint, and stress tests.
  llmbench now checks `--help` once and uses `-lm none` / `-lm mlock` on new builds,
  while keeping the old flags for older builds.
- `llama-bench` previously continued silently with mmap in these builds; it now loads
  correctly without mmap. If a build must run without the option, a translated warning is
  shown in the terminal and summary.
- On Windows, the kernel process `System` (PID 4) is no longer reported as a foreign GPU
  process.

### llama-server startup failures are reported immediately with the real cause

- Fix: when `llama-server` exited immediately during startup (crash, rejected parameter,
  etc.), soak/endpoint/stress tests used to wait up to 300 seconds and then only report
  `llama-server did not become ready: All connection attempts failed`. The exited process
  is now detected immediately; the error includes a readable exit code (for example
  `0xC0000005 – crash`), the last server-log lines, and the log path.
- An already occupied port is detected before startup and reported clearly.
- Windows setup now checks `llama-server --version` in addition to `llama-bench` during
  startup probing. If the server build crashes, the fallback chain tries the next CUDA
  build, then Vulkan, then CPU.
- Before every test, measurement waits up to 15 seconds for the GPU to become idle after
  the previous test. The warning that the GPU was already busy before a test is now shown
  only when utilization remains elevated after that wait.
- Monitor warnings are translated.

### Windows: llama.cpp automatically falls back to a working build

- Fix: if the selected llama.cpp build crashed on first startup (for example `cuda-13.4`
  with exit code `-1073741819` = `0xC0000005`, access violation), setup previously
  aborted completely. It now tries a sequence of builds: the best matching CUDA version
  (highest <= driver-reported support), other builds in the same major version, an older
  CUDA major version such as `cuda-12.4`, Vulkan, then CPU. The first working build is
  installed.
- GPUs below compute capability 7.5 (for example Pascal) skip CUDA-13 builds; GPU and
  compute capability are shown.
- Readable error descriptions replace raw numbers (crash, missing DLL, unsupported CPU
  instruction set); all startup probes are logged in `.runtime/llama-probe.log`.
- A warning is shown when only Vulkan/CPU works instead of CUDA, because those results are
  not directly comparable to CUDA servers. An explicitly selected fallback build is
  recorded and is not replaced by the crashing build on the next startup.
- `LLMBENCH_LLAMACPP_BUILD_BACKEND=auto|cuda|vulkan|cpu` now also applies on Windows.
- Package selection and installation live in `scripts/lib/LlamaCpp.psm1` and are covered
  by pwsh tests.

### Setup: NVIDIA driver check, reboot continuation, backend selection

- Windows now verifies that an NVIDIA GPU and a sufficiently new driver (580+, required
  for the CUDA-13 image) are present before Docker GPU setup. If the driver is missing or
  too old, setup shows a clear message and offers to open the official NVIDIA driver page;
  drivers are never installed silently. WSL/Docker installation is skipped in that case
  and auto mode continues natively.
- If an installation requires a reboot, setup can resume automatically after the next
  login through a one-time RunOnce entry and can restart Windows immediately. This also
  applies to `START_BENCHMARK.bat`.
- New backend selection during setup (`python -m llmbench.backend_select`, Windows and
  Linux): a table shows status and download size, setup asks before each image download,
  then selects the default backend (`tools.backend`). Without Docker, nothing is
  attempted; failure of an optional backend does not abort setup.

### Language system everywhere + unified terminal UI

- Language (German/English) is selected **at the very beginning** of
  `setup.bat`/`setup.sh` or the launcher scripts, stored in `.runtime/language`, and
  used everywhere: installer scripts, Python CLI, reports, and the Docker container
  (`LLMBENCH_LANG` is passed through `compose.yaml`).
- All Windows scripts (PowerShell) and Linux/macOS scripts (Bash) load text from
  `scripts/locales/{de,en}.psd1` or `{de,en}.sh` and use shared UI helpers
  (`scripts/lib/UI.psm1`, `scripts/lib/ui.sh`): header, section lines, colored
  `[+]`/`[OK]`/`[!]`/`[X]` messages, numbered menus with a marked default,
  yes/no prompts (`j/n` or `y/n`), and download progress with speed and ETA.
- `setup.bat`/`START_BENCHMARK.bat` are now thin launchers; logic lives in
  `scripts/SETUP.ps1` and `scripts/START_BENCHMARK.ps1`.
- Model selection, setup wizard, stress tests, backend installation, and Docker messages
  are translated; model selection uses a table.
- Linux `setup.sh` now also asks before each installation (Python, Docker Engine, Compose
  plugin, NVIDIA Container Toolkit) and runs with macOS Bash 3.2.
- New `tests/test_i18n_coverage.py` verifies that every runtime text is available in all
  supported languages; `tests/test_installer_scripts.py` actually executes installer
  scripts against fakes (pwsh/bash).
- Fix: `llmbench bootstrap`, which runs at every start, previously reset the selected
  language in `benchmark.yaml` to German.
- Fix: the status value "timeout" appeared in German inside English reports; five PDF
  labels were missing English translations.

### Windows setup installs missing components after confirmation

- `setup.bat` detects missing WSL2/Ubuntu, Docker Desktop, and Python 3.10+, asks
  `[J/n]`, and can download/install the component automatically (Docker Desktop through
  winget or the official installer; Python through the existing SHA256-verified bootstrap).
- Docker Desktop is started when needed and can be switched to Linux containers; setup
  waits up to five minutes for readiness.
- If installation requires a reboot, setup ends with a clear message (exit code 3010)
  instead of a PowerShell stack trace and no longer incorrectly falls back to native mode.
- `LLMBENCH_AUTO_INSTALL=1` installs without confirmation; `=0` never installs.

### Previously documented v1.6.0 changes

#### vLLM as the second backend (via Docker)

- New `vllm` backend: `tools.backend: vllm` in `benchmark.yaml` benchmarks a vLLM
  server instead of llama.cpp. vLLM runs exclusively as a Docker container using the
  official `vllm/vllm-openai` image, with no local pip/venv setup. Windows
  (Docker Desktop/WSL2) and Linux (native Docker) therefore behave consistently.
- Prompt, generation, and long-context measurements use calibrated HTTP requests against
  the OpenAI-compatible `/v1/completions` endpoint in the new `llmbench/http_bench.py`
  module, including protection against vLLM prefix caching: every fill prompt gets a
  unique nonce so repeated tests cannot accidentally measure a cache hit instead of real
  prompt processing.
- New commands `llmbench install-backend --backend vllm` and
  `llmbench uninstall-backend --backend vllm [--purge-models]`: automated install
  (image pull) and complete removal (container, image, optionally model volume). Backends
  must not be install-only.
- `llmbench compare --strict` now rejects comparisons between runs using different
  backends (for example llama.cpp vs vLLM), because tokens/s are not directly comparable
  across backend implementations.
- `BenchmarkBackend` adds optional `begin_profile`/`end_profile` hooks for backends
  that start a server once per profile rather than once per test type; existing llama.cpp
  configurations are unaffected.

#### AMD GPU live telemetry (rocm-smi)

- New `AmdProvider` supplies live GPU utilization, VRAM, temperature, and power for AMD
  GPUs through `rocm-smi --json`. Previously AMD had only one-time hardware detection.
- When multiple GPU vendors are present, a new `CompositeProvider` uses all available
  sources in parallel instead of selecting only the first vendor.
- Fix: `telemetry_source` in result files was incorrectly reported as `cpu_only` for
  non-NVIDIA sources even when real GPU telemetry was present.

#### Project infrastructure

- Added `CONTRIBUTING.md`, `ROADMAP.md`, and GitHub issue/PR templates under
  `.github/` as the foundation for additional backends (Ollama, TGI) and GPU vendors
  (Intel).

## 1.4.1

### Power-saving warning for Linux desktops (for example Ubuntu 24.04 LTS)

- `llmbench doctor` now also detects the active `power-profiles-daemon` profile
  (standard on Ubuntu Desktop with GNOME) and warns when it is not set to
  `performance`. Ubuntu Desktop normally starts in `balanced`, which can materially
  reduce tokens/s compared with servers using a fixed `cpupower` governor and therefore
  distort server comparisons. The recommended fix is shown directly:
  `sudo powerprofilesctl set performance` or
  `sudo cpupower frequency-set -g performance` when no power-profiles-daemon is active.
- `hardware.json`, `report.html`, and `report.pdf` now show the active
  power-profiles-daemon profile in the "Power plan" field in addition to the CPU governor.

## 1.4.0

### Automatic llama.cpp installation on Linux/macOS

- `setup.sh`, `START_BENCHMARK.sh`, and `llmbench setup` now install llama.cpp
  automatically instead of failing when `llama-bench`/`llama-server` are missing
  under `tools/llama.cpp/`, matching the existing Windows behavior.
- New `llmbench/llama_cpp_setup.py` downloads a suitable prebuilt release from
  `ggml-org/llama.cpp`: with a detected GPU, Linux first tries a Vulkan build
  (`llama-*-bin-ubuntu-vulkan-<arch>.tar.gz`), which can work across NVIDIA/AMD/Intel
  because llama.cpp does not publish prebuilt Linux CUDA packages. If Vulkan cannot start
  (for example due to a missing driver), setup falls back to a CPU build
  (`llama-*-bin-ubuntu-<arch>.tar.gz`). macOS uses the matching
  `llama-*-bin-macos-<arch>.tar.gz` release; Metal is already included on arm64.
- New command
  `llmbench install-llama-cpp [--root .] [--tag b10604] [--force]` for manual
  installation or a fixed build pin. It respects `llama-cpp-version.txt` and the
  `LLMBENCH_LLAMACPP_TAG` environment variable.
- An existing working build is not downloaded again; setup verifies
  `.llama-build.json` and performs a startup probe.

### Colored result overview in the terminal

- `llmbench run` now prints results directly in the terminal after every run using the
  same major sections as `report.html`/`report.pdf` (hardware cards, test conditions,
  benchmark/telemetry tables by profile, endpoint/soak values, notes), formatted with
  `rich`. This is especially useful on Linux servers accessed over SSH without a desktop.
- `--plain` and redirected output (not a real terminal) automatically use the previous
  simple text table without colors or box drawing.

### Soak test (CPU + GPU simultaneously)

- New `soak` test starts a CPU-only and a GPU server at the same time and keeps both
  under sustained load to expose thermal throttling. Previous pp/tg tests often lasted
  only seconds, too short for hardware to reach thermal equilibrium.
- It runs by default as part of every `llmbench run`: a short pass
  (`soak.duration_short_seconds`, default 5 minutes) and a long pass
  (`soak.duration_long_seconds`, default 30 minutes).
- Throttling heuristic compares tokens/s in the early part of the run (10–30%) against the
  late part (70–100%). A drop above `soak.throttle_tps_drop_fraction` (default 15%) is
  treated as a throttling indication and appears as a warning in the report.
- `llmbench bootstrap` now creates a `CPU-Only` profile (`gpu_layers: 0`) in addition
  to `Full-GPU` for newly detected models. This is required by the soak test and also
  makes the pure CPU path directly comparable in normal pp/tg tests.
- Results appear in `report.html`, `report.pdf`, `summary.json`
  (`models[].soak`), `comparison.html`, and `comparison.pdf`.
- `ResourceMonitor` can mark multiple target processes as owned load through
  `set_target_pids`, so the CPU and GPU servers do not report each other as foreign load.
- Disable with `soak.enabled: false`.

### Hardware selection (`--hardware`)

- New `llmbench run --hardware {cpu,gpu,both}` option (default `both`) restricts the
  run to profiles with `gpu_layers: 0` (`cpu`), profiles with non-zero
  `gpu_layers` (`gpu`, including hybrid profiles), or all profiles (`both`).
- The soak test runs only with `both` because it needs CPU and GPU at the same time.
  With `cpu` or `gpu` it is skipped and the report explains why.
- If a model has no profile matching the selected hardware, it is skipped with a report
  note instead of aborting the run; the endpoint test behaves the same way when it needs
  a compatible profile.
- `START_BENCHMARK.bat` and `START_BENCHMARK.sh` now ask for the hardware selection
  interactively immediately after benchmark duration.

## 1.3.0

### Live display during a run

- New terminal status line shows the running test, elapsed time, progress from
  `llama-bench --progress`, GPU utilization, VRAM, power draw, temperature, and ETA.
  Previously there was no live feedback during a run.
- `llama-bench` output is now read concurrently instead of being fully buffered.
  Progress messages use carriage returns instead of line breaks and are handled
  explicitly.
- If the installed build does not support `--progress`, the test is retried once without
  it instead of failing.
- Every individual result appears immediately after its test rather than only in the final
  report.
- ETA is averaged per test type because long-context tests take much longer than prompt
  tests and a global average would be misleading.
- Without a terminal (for example redirected output), the display automatically switches
  to line-oriented text. It can be forced with `llmbench run --plain`.
- A result table is printed in the terminal at the end.

### PDF report

- Every run now also generates `report.pdf`: server information, evidence of test
  conditions, result tables and bar charts for each model/profile, telemetry, and endpoint
  values.
- Prompt processing and text generation use separate charts; a shared scale would make
  generation bars unreadable.
- If PDF generation fails, the run remains valid and the reason is added to
  `summary.json`.
- New dependency: `reportlab`.

### Web dashboard removed

- `llmbench serve`, `llmbench/server.py`, and the complete `web/` directory were
  removed together with `fastapi`, `uvicorn`, and the `[web]` extra. The terminal
  live display replaces the dashboard.

## 1.2.0

### Reproducibility

- `summary.json` now contains the actual configuration used, a configuration fingerprint,
  llmbench version, llama.cpp build, and SHA256 of the llama-bench executable.
- `llmbench compare` checks whether runs are comparable before comparing them:
  configuration, llama.cpp build, model SHA256, and profile settings. Differences are
  shown at the top of the report.
- New `llmbench compare --strict` switch returns exit code 1 on incompatibilities.
- Automatic llama.cpp discovery no longer searches the working directory, PATH, and system
  locations, preventing a deliberately pinned version from being silently replaced by
  another. Legacy behavior is available with `--allow-system-search`.
- Model discovery now scans only the project's model directory, not
  `C:/llm_models` or `~/.cache/llama.cpp/models`.
- Model names are made unique. Two GGUF files with the same filename no longer overwrite
  each other in the result directory.
- Result directories use UTC timestamps.

### Measurement methodology

- `llama-server` starts with the same core parameters as `llama-bench` (batch, ubatch,
  Flash Attention, KV-cache types).
- Endpoint tests set `ignore_eos` and a fixed seed so token count per request does not
  fluctuate.
- Added warmup requests before measurement (`endpoint.warmup_requests`).
- `benchmark.timeout_seconds` limits every individual test; overruns are recorded as
  `timeout` instead of hanging the run.
- The monitor detects foreign GPU processes and records a warning; it also captures an
  idle baseline before load.
- Windows power plan and Linux CPU governor are recorded.

### Reports

- Failed and aborted tests are visible as such in comparisons instead of appearing as
  empty cells.
- Comparison reports now include endpoint results (system TPS, TTFT) and an efficiency
  table in tokens/s per watt.
- All GPUs are shown, not only the first one.
- Missing TTFT values display as "—" instead of 0.00 ms.
- Raw telemetry samples live only in `raw_*.json`; `summary.json` therefore remains
  manageable even after long runs.
- Reports support dark mode.

### Web dashboard

- Wildcard CORS access was removed.
- State-changing endpoints validate browser Fetch Metadata, preventing a foreign website
  from starting benchmarks or overwriting the configuration.
- `/api/runs/{id}` validates paths and rejects access outside the result directory.
- `GET /api/config` now correctly returns file content instead of always being empty.
- Saving creates `benchmark.yaml.bak`, validates the configuration, and normalizes
  `flash_attention`.
- `--allow-remote` intentionally exposes the dashboard to the network and then requires
  an access token.

### Windows setup

- `START_BENCHMARK_CORE.ps1` no longer resolves llama.cpp through `/releases/latest`.
  That endpoint could point to an old release without Windows assets and cause setup to
  fail with "No suitable llama.cpp asset found". Setup now walks the release list and
  chooses the newest release that actually contains the required files.
- llama.cpp can be pinned through `llama-cpp-version.txt`, parameter `-LlamaCppTag`,
  or environment variable `LLMBENCH_LLAMACPP_TAG`. Without a pin, the installed version
  depended on when setup was run.
- CUDA detection falls back to the driver version when the `nvidia-smi` header cannot be
  parsed and reports where the value came from. Previously it silently fell back to
  cuda-12.4.
- All PowerShell scripts are stored as UTF-8 **with BOM**. Windows PowerShell 5.1 otherwise
  read them as ANSI and corrupted umlauts.
- `START_BENCHMARK.bat` and `UPDATE_DEPENDENCIES.bat` pass through arguments.
- The wrapper passes parameters to the core script through hashtable splatting. Array
  splatting could let `-Config` slip through as a value so `benchmark.yaml` landed in
  the next parameter. Both scripts now use `[CmdletBinding()]` and avoid positional
  binding.
- A requested llama.cpp tag is validated for plausibility; a missing release is reported
  as a clear message instead of a raw HTTP 404 from `Invoke-RestMethod`. GitHub API rate
  limits are also reported explicitly.
- Added `llama-cpp-version.txt` template at project root.
- The post-install startup probe uses `--list-devices`; `llama-bench` has no
  `--version`. The probe also checks whether backends loaded successfully and uses
  `Start-Process` with separate output channels so stderr does not become an unreadable
  `NativeCommandError`.
- `llmbench doctor` checks long forms of required flags (`--flash-attn`, `--n-depth`,
  …). The short form `-d` also appeared inside `-dev` and `--delay`, so it could not
  safely detect missing support. The report now shows devices recognized by the build.
- Windows setup installs the package with the web extras, matching `setup.bat`.

### Other

- Version numbers were unified to 1.2.0.
- `setup.sh` and `setup.bat` install the package with web extras.
- `endpoint.api_key` is now actually sent as an Authorization header.
- The setup wizard asks for the server name.
- `llmbench doctor` checks supported llama-bench flags, VRAM fit, and free disk space.
- Ruff configuration added to `pyproject.toml`; all findings fixed.

## 1.1.1

- `winget` is no longer required for Python installation.
- If Python 3.10+ is missing, Python 3.12.10 is downloaded directly from `python.org`.
- Python is installed project-locally under `.runtime/python`; no PATH modification or
  system-wide installation is required.
- The official Python installer is verified with SHA256 before execution.
- Windows x64 and ARM64 are supported.
- `scripts/START_BENCHMARK.ps1` is now a bootstrap wrapper so direct PowerShell startup
  also works without winget.

## 1.1.0

- Windows one-click setup through `START_BENCHMARK.bat`.
- Python 3.12 is configured automatically when needed.
- Virtual environment and Python dependencies are configured automatically.
- The current official `llama.cpp` release is downloaded automatically.
- Automatic selection of CUDA 13.3, CUDA 12.4, or CPU build.
- Required CUDA runtime DLLs are installed automatically.
- The installed llama.cpp build is pinned for reproducible tests.
- `UPDATE_DEPENDENCIES.bat` supports explicit dependency/llama.cpp updates.
- Automatic discovery of GGUF models under `models/`.
- New models are added to `benchmark.yaml` automatically.
- Download directories and GGUF files are excluded from Git.
- Added bootstrap tests.
