# Telemetry contract

[🇩🇪 Deutsch](telemetry.md) | [Overview](README.en.md)

## Purpose

Telemetry describes system state while a workload runs. It is task-independent and should
therefore be shared across text, speech, image, and enterprise workloads.

## Current state

`TelemetryProvider` already exists with NVIDIA, AMD, Intel, and fallback paths, plus
`CompositeProvider` for multiple sources. Existing fields and providers remain compatible.
If a device or vendor fails in one round, the positions of the remaining devices stay stable
(empty values instead of shifted indices).

## Core rules

- An unavailable field is `null`/not measured, not automatically `0`.
- Measurement source and scope must remain traceable.
- Component energy may only be compared when scope and component coverage are compatible.
- Raw samples and aggregated values must remain distinguishable.
- Telemetry failure should only abort a benchmark when that measurement was explicitly
  configured as mandatory.

## Shared target domains

Long term, the common telemetry layer should be able to carry values from:

```text
CPU utilization / temperature / package power
RAM usage
GPU utilization / VRAM / temperature / power
memory-bandwidth observations
disk I/O
network I/O
process ownership / foreign load
thermal/throttling indicators
```

Not every platform is required to provide every field.

## Provenance

Every derived efficiency or telemetry value must retain enough metadata to identify:

- which provider measured it,
- which component was measured,
- which interval was used,
- whether the value was directly observed or calculated.

This provenance is part of comparability and must not be lost in reporting.

## Device identity and partial failures

AMD retains discovered card IDs across sampling rounds. Missing cards and failed CLI calls produce empty slots rather than shifting subsequent GPUs. CompositeProvider reserves global slots by provider and local device ID; newly discovered devices append. It copies samples instead of mutating upstream indices.

NVML sensors are read independently: an unavailable temperature sensor preserves memory, utilization and power readings. Invalid numeric sensor values become `null`; power integration bridges neither invalid values nor sampling gaps. Mocked AMD/Intel response tests do not replace physical hardware qualification.
