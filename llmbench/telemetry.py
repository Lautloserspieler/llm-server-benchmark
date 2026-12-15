from __future__ import annotations

import abc
import contextlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any

from .utils import command_exists, run_capture


@dataclass
class GpuSample:
    index: int
    # None = Wert vom Provider nicht lieferbar (nie als 0 erfinden).
    util_gpu_percent: float | None
    util_memory_percent: float | None
    memory_used_bytes: int | None
    memory_total_bytes: int | None
    temperature_c: float | None
    power_w: float | None
    compute_pids: list[int]


def _finite_number(raw: Any) -> float | None:
    """Invalid sensor values are unavailable, never NaN/Inf or boolean numbers."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _empty_sample(index: int) -> GpuSample:
    """Placeholder for a device that could not be read this round (all None)."""
    return GpuSample(
        index=index,
        util_gpu_percent=None,
        util_memory_percent=None,
        memory_used_bytes=None,
        memory_total_bytes=None,
        temperature_c=None,
        power_w=None,
        compute_pids=[],
    )


class TelemetryProvider(abc.ABC):
    """Base class for hardware telemetry providers."""

    def __init__(self) -> None:
        self.initialized = False

    @abc.abstractmethod
    def initialize(self) -> bool:
        """Initialize the provider. Return True if successful."""
        raise NotImplementedError
    @abc.abstractmethod
    def sample_gpus(self) -> list[GpuSample]:
        """Sample current GPU metrics."""
        raise NotImplementedError
    def device_indices(self) -> list[int]:
        """Known vendor-local IDs, without taking another hardware sample."""
        return []

    @abc.abstractmethod
    def shutdown(self) -> None:
        """Clean up resources."""
        raise NotImplementedError
class NvidiaProvider(TelemetryProvider):
    """NVML-based telemetry for NVIDIA GPUs with singleton initialization."""

    TELEMETRY_SOURCE: str = "nvml"

    _instance: NvidiaProvider | None = None
    _initialized_once: bool = False

    def __new__(cls) -> NvidiaProvider:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if NvidiaProvider._initialized_once:
            return
        super().__init__()
        self._nvml: Any = None
        self._handles: list[Any] = []
        NvidiaProvider._initialized_once = True

    def initialize(self) -> bool:
        if self.initialized:
            return True
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i)
                for i in range(pynvml.nvmlDeviceGetCount())
            ]
            self.initialized = True
            return True
        except Exception:
            self.initialized = False
            return False

    def device_indices(self) -> list[int]:
        return list(range(len(self._handles)))

    def sample_gpus(self) -> list[GpuSample]:
        if not self._nvml:
            return []

        out = []
        for idx, handle in enumerate(self._handles):
            sample = _empty_sample(idx)
            # NVML exposes independent sensors. One unavailable sensor must not
            # erase valid memory, utilization, power or temperature readings.
            with contextlib.suppress(Exception):
                memory = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                used, total = _finite_number(memory.used), _finite_number(memory.total)
                sample.memory_used_bytes = int(used) if used is not None else None
                sample.memory_total_bytes = int(total) if total is not None else None
            with contextlib.suppress(Exception):
                util = self._nvml.nvmlDeviceGetUtilizationRates(handle)
                sample.util_gpu_percent = _finite_number(util.gpu)
                sample.util_memory_percent = _finite_number(util.memory)
            with contextlib.suppress(Exception):
                sample.temperature_c = _finite_number(
                    self._nvml.nvmlDeviceGetTemperature(handle, self._nvml.NVML_TEMPERATURE_GPU)
                )
            with contextlib.suppress(Exception):
                power = _finite_number(self._nvml.nvmlDeviceGetPowerUsage(handle))
                sample.power_w = power / 1000.0 if power is not None else None
            with contextlib.suppress(Exception):
                sample.compute_pids = [int(proc.pid) for proc in self._nvml.nvmlDeviceGetComputeRunningProcesses(handle)]
            out.append(sample)
        return out

    def shutdown(self) -> None:
        if self._nvml:
            with contextlib.suppress(Exception):
                self._nvml.nvmlShutdown()
        self._nvml = None
        self._handles = []
        self.initialized = False
        NvidiaProvider._instance = None
        NvidiaProvider._initialized_once = False


class AmdProvider(TelemetryProvider):
    """rocm-smi-based telemetry for AMD GPUs.

    Unlike NvidiaProvider (NVML, a persistent library handle), rocm-smi is a
    CLI tool: every sample is its own subprocess call, so there is no handle
    to hold onto and shutdown() is a no-op.
    """

    TELEMETRY_SOURCE: str = "rocm_smi"

    # Candidate JSON key names per metric, tried in order. rocm-smi's key
    # naming has changed across ROCm releases (spacing, sensor naming,
    # "Average" vs "Current" power), so we probe a short list of known
    # variants instead of hardcoding a single key. NOTE: these candidates are
    # based on documented/observed rocm-smi flag and key names, not verified
    # against a real device in this sandbox (no rocm-smi binary available
    # here) - please sanity-check against `rocm-smi --showuse --showmeminfo
    # vram --showtemp --showpower --json` on real AMD hardware before
    # relying on this in production.
    _UTIL_KEYS = ("GPU use (%)", "GPU Use (%)")
    _MEM_UTIL_KEYS = ("GPU memory use (%)", "GPU Memory Allocated (VRAM%)")
    _MEM_USED_BYTES_KEYS = ("VRAM Total Used Memory (B)",)
    _MEM_TOTAL_BYTES_KEYS = ("VRAM Total Memory (B)",)
    # MiB-flavored fallbacks seen on some older/alternate rocm-smi builds.
    _MEM_USED_MB_KEYS = ("VRAM Total Used Memory (MB)", "GPU Memory Used (MB)")
    _MEM_TOTAL_MB_KEYS = ("VRAM Total Memory (MB)", "GPU Memory Total (MB)")
    _TEMP_KEYS = (
        "Temperature (Sensor edge) (C)",
        "Temperature (Sensor junction) (C)",
        "Temperature (Sensor mem) (C)",
        "Temperature (C)",
    )
    _POWER_KEYS = (
        "Average Graphics Package Power (W)",
        "Current Socket Graphics Package Power (W)",
        "Average Graphics Package Power(W)",
        "Card Power (W)",
    )

    def __init__(self) -> None:
        super().__init__()
        self._devices: list[int] = []

    def initialize(self) -> bool:
        self._devices = []
        if not command_exists("rocm-smi"):
            self.initialized = False
            return False
        try:
            # Lightweight probe: confirm the tool actually runs (driver
            # loaded, permissions ok, ...), not just that the binary exists.
            cp = run_capture(["rocm-smi", "--showuse", "--json"], timeout=5)
            if cp.returncode != 0:
                self.initialized = False
                return False
            data = json.loads(cp.stdout)
            self._devices = self._card_indices(data)
            self.initialized = bool(self._devices)
            return self.initialized
        except Exception:
            self.initialized = False
            return False

    @staticmethod
    def _card_indices(data: Any) -> list[int]:
        if not isinstance(data, dict):
            return []
        return sorted(int(key[4:]) for key, info in data.items()
                      if key.startswith("card") and key[4:].isascii() and key[4:].isdigit() and isinstance(info, dict))

    def device_indices(self) -> list[int]:
        return list(self._devices)

    @staticmethod
    def _first_value(info: dict[str, Any], keys: tuple[str, ...]) -> Any:
        for key in keys:
            if key in info:
                return info[key]
        return None

    @classmethod
    def _first_float(cls, info: dict[str, Any], keys: tuple[str, ...]) -> float | None:
        raw = cls._first_value(info, keys)
        if raw is None:
            return None
        return _finite_number(raw)

    @classmethod
    def _memory_bytes(
        cls, info: dict[str, Any], bytes_keys: tuple[str, ...], mb_keys: tuple[str, ...]
    ) -> int | None:
        raw_bytes = cls._first_float(info, bytes_keys)
        if raw_bytes is not None:
            return int(raw_bytes)
        # Fallback: some rocm-smi builds report VRAM in MB instead of bytes.
        raw_mb = cls._first_float(info, mb_keys)
        if raw_mb is not None:
            scaled = _finite_number(raw_mb * 1024 * 1024)
            return int(scaled) if scaled is not None else None
        return None

    def sample_gpus(self) -> list[GpuSample]:
        if not self.initialized:
            return []
        try:
            cp = run_capture(
                ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showtemp",
                 "--showpower", "--json"],
                timeout=10,
            )
            if cp.returncode != 0:
                return [_empty_sample(index) for index in self._devices]
            data = json.loads(cp.stdout)
        except Exception:
            return [_empty_sample(index) for index in self._devices]

        if not isinstance(data, dict):
            return [_empty_sample(index) for index in self._devices]

        out: list[GpuSample] = []
        # Keep the discovered roster through reordered, incomplete or failed
        # rounds. New devices append instead of moving an existing device.
        for index in self._card_indices(data):
            if index not in self._devices:
                self._devices.append(index)
        for index in self._devices:
            info = data.get(f"card{index}")
            if not isinstance(info, dict):
                out.append(_empty_sample(index))
                continue

            # Unavailable sensors stay None; a missing value is never invented as 0.
            util_gpu = self._first_float(info, self._UTIL_KEYS)
            util_mem = self._first_float(info, self._MEM_UTIL_KEYS)
            mem_used = self._memory_bytes(info, self._MEM_USED_BYTES_KEYS, self._MEM_USED_MB_KEYS)
            mem_total = self._memory_bytes(
                info, self._MEM_TOTAL_BYTES_KEYS, self._MEM_TOTAL_MB_KEYS
            )
            temp = self._first_float(info, self._TEMP_KEYS)
            power = self._first_float(info, self._POWER_KEYS)

            out.append(
                GpuSample(
                    index=index,
                    util_gpu_percent=util_gpu,
                    util_memory_percent=util_mem,
                    memory_used_bytes=mem_used,
                    memory_total_bytes=mem_total,
                    temperature_c=temp,
                    power_w=power,
                    # rocm-smi's per-process GPU usage needs a separate call
                    # (--showpids) that isn't easily combined with the single
                    # metrics call above without doubling subprocess overhead
                    # per sample. Known gap vs. NVML; monitor.py's foreign-
                    # process detection already degrades gracefully to an
                    # empty diff when compute_pids is empty.
                    compute_pids=[],
                )
            )
        return out

    def shutdown(self) -> None:
        # No persistent handle to release - each sample is its own
        # subprocess call.
        self.initialized = False
        self._devices = []


class IntelProvider(TelemetryProvider):
    """xpu-smi-based telemetry for Intel GPUs (Arc / Data Center GPU).

    Discovery via `xpu-smi discovery -j`, then one `xpu-smi stats -d <id> -j`
    subprocess call per GPU and sample. Like AmdProvider there is no
    persistent handle, so shutdown() is a no-op. Metrics xpu-smi does not
    report stay None (never invented as 0); compute_pids is left empty.
    NOTE: JSON key names follow the documented xpu-smi output
    (`device_list`, `device_level[].metrics_type/value`); not verified on a
    real device in this sandbox.
    """

    TELEMETRY_SOURCE: str = "xpu_smi"
    # Per-device subprocess timeout; kept short so a hung xpu-smi cannot stall
    # the monitor loop for long (a dead device costs one timeout per sample).
    _STATS_TIMEOUT_S = 3

    _UTIL_TYPES = ("XPUM_STATS_GPU_UTILIZATION",)
    _MEM_UTIL_TYPES = ("XPUM_STATS_MEMORY_UTILIZATION",)
    _MEM_USED_TYPES = ("XPUM_STATS_MEMORY_USED",)  # MiB
    _TEMP_TYPES = ("XPUM_STATS_GPU_CORE_TEMPERATURE",)  # no memory-temp fallback: different sensor
    _POWER_TYPES = ("XPUM_STATS_POWER",)
    _MEM_TOTAL_KEYS = ("memory_physical_size_byte", "memory_physical_size_bytes")

    def __init__(self) -> None:
        super().__init__()
        self._devices: list[int] = []
        self._totals: dict[int, int | None] = {}

    @staticmethod
    def _to_float(raw: Any) -> float | None:
        return _finite_number(raw)

    def initialize(self) -> bool:
        self._devices = []
        self._totals = {}
        if not command_exists("xpu-smi"):
            self.initialized = False
            return False
        try:
            cp = run_capture(["xpu-smi", "discovery", "-j"], timeout=10)
            if cp.returncode != 0:
                self.initialized = False
                return False
            data = json.loads(cp.stdout)
            for dev in data.get("device_list") or []:
                if not isinstance(dev, dict):
                    continue
                try:
                    dev_id = int(dev["device_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                if dev_id < 0 or dev_id in self._devices:
                    continue
                self._devices.append(dev_id)
                total = None
                for key in self._MEM_TOTAL_KEYS:
                    raw = self._to_float(dev.get(key))
                    if raw is not None and raw > 0:
                        total = int(raw)
                        break
                self._totals[dev_id] = total
        except Exception:
            self._devices = []
            self._totals = {}
            self.initialized = False
            return False
        self.initialized = bool(self._devices)
        return self.initialized

    @classmethod
    def _metric(cls, metrics: dict[str, Any], types: tuple[str, ...]) -> float | None:
        for t in types:
            value = cls._to_float(metrics.get(t))
            if value is not None:
                return value
        return None

    def _sample_device(self, dev_id: int) -> GpuSample:
        """Sample one device; on any failure return an all-None sample so the
        device keeps its position in the list."""
        try:
            cp = run_capture(["xpu-smi", "stats", "-d", str(dev_id), "-j"], timeout=self._STATS_TIMEOUT_S)
            if cp.returncode != 0:
                return _empty_sample(dev_id)
            data = json.loads(cp.stdout)
        except Exception:
            return _empty_sample(dev_id)
        if not isinstance(data, dict):
            return _empty_sample(dev_id)
        if "device_id" in data and str(data["device_id"]) != str(dev_id):
            return _empty_sample(dev_id)
        if not isinstance(data.get("device_level", []), list):
            return _empty_sample(dev_id)
        metrics: dict[str, Any] = {}
        for entry in data.get("device_level") or []:
            if isinstance(entry, dict) and "metrics_type" in entry:
                metrics[str(entry["metrics_type"])] = entry.get("value")

        used_mib = self._metric(metrics, self._MEM_USED_TYPES)
        scaled = _finite_number(used_mib * 1024 * 1024) if used_mib is not None else None
        used = int(scaled) if scaled is not None else None
        return GpuSample(
            index=dev_id,
            util_gpu_percent=self._metric(metrics, self._UTIL_TYPES),
            util_memory_percent=self._metric(metrics, self._MEM_UTIL_TYPES),
            memory_used_bytes=used,
            memory_total_bytes=self._totals.get(dev_id),
            temperature_c=self._metric(metrics, self._TEMP_TYPES),
            power_w=self._metric(metrics, self._POWER_TYPES),
            compute_pids=[],
        )

    def device_indices(self) -> list[int]:
        return list(self._devices)

    def sample_gpus(self) -> list[GpuSample]:
        if not self.initialized:
            return []
        return [self._sample_device(dev_id) for dev_id in self._devices]

    def shutdown(self) -> None:
        self.initialized = False


class DefaultProvider(TelemetryProvider):
    """Fallback provider that samples nothing for GPUs."""

    TELEMETRY_SOURCE: str = "none"

    def initialize(self) -> bool:
        self.initialized = True
        return True

    def sample_gpus(self) -> list[GpuSample]:
        return []

    def shutdown(self) -> None:
        pass


class CompositeProvider(TelemetryProvider):
    """Combines several vendor providers into one, for multi-vendor systems.

    sample_gpus() concatenates each sub-provider's samples in a fixed,
    deterministic order (NVIDIA, AMD, then Intel - see get_telemetry_provider)
    and assigns stable global slots by vendor-local device ID, since
    monitor.py aggregates per-GPU stats by indexing into `s["gpus"][idx]` and
    assumes a stable ordering across samples.
    """

    TELEMETRY_SOURCE: str = "composite"

    def __init__(self, providers: list[TelemetryProvider]) -> None:
        super().__init__()
        self._providers = providers
        self.initialized = bool(providers)
        # Stable global slots keyed by provider and vendor-local device ID.
        # Seed from discovery so a failure in the first round cannot shift the
        # devices of another vendor when the failed provider recovers.
        self._device_keys = [(slot, index) for slot, provider in enumerate(providers)
                             for index in provider.device_indices()]

    def initialize(self) -> bool:
        # Sub-providers are expected to already be initialized by the
        # factory before being handed to CompositeProvider.
        self.initialized = bool(self._providers)
        return self.initialized

    def sample_gpus(self) -> list[GpuSample]:
        observed: dict[tuple[int, int], GpuSample] = {}
        for slot, provider in enumerate(self._providers):
            try:
                samples = provider.sample_gpus()
            except Exception:
                samples = []
            for sample in samples:
                key = (slot, sample.index)
                if key not in self._device_keys:
                    self._device_keys.append(key)
                observed[key] = sample
        # Copy samples: changing an input index would corrupt provider-local IDs
        # if a provider returns the same objects again on the next round.
        return [replace(observed[key], index=index) if key in observed else _empty_sample(index)
                for index, key in enumerate(self._device_keys)]

    def shutdown(self) -> None:
        for provider in self._providers:
            with contextlib.suppress(Exception):
                provider.shutdown()
        self.initialized = False


def get_telemetry_provider() -> TelemetryProvider:
    """
    Factory to select the best available telemetry provider(s).

    Tries every known vendor provider and keeps the ones that initialize
    successfully. If exactly one succeeds, that bare provider is returned
    directly (not wrapped in CompositeProvider) so `telemetry_source`
    reporting stays maximally backward-compatible with existing result
    files (e.g. the common NVIDIA-only case keeps reporting "nvml" instead
    of "composite"). Only when 2+ providers succeed - a rare multi-vendor
    box - do we wrap them in CompositeProvider to combine their samples.
    """
    candidates: list[TelemetryProvider] = [NvidiaProvider(), AmdProvider(), IntelProvider()]
    initialized = [p for p in candidates if p.initialize()]

    if len(initialized) == 1:
        return initialized[0]
    if len(initialized) >= 2:
        return CompositeProvider(initialized)

    return DefaultProvider()
