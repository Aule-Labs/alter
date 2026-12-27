# ADR 0004: CPU-only native execution and bounded browser WebGPU

- Status: accepted
- Date: 2026-12-26

## Context

Alter's native PyTorch runner can select CPU, CUDA, or Apple MPS. The browser
workbench has a narrow WebGPU path for the explicit Dense v1 format. Rangan
requested that Alter avoid GPU use or use only limited browser WebGPU. The
product definition sets a 3 GB ceiling for browser GPU work, while browser APIs
do not expose total free device memory.

## Decision

- Run native model inference, experiments, and benchmarks on CPU only. Reject
  CUDA and MPS explicitly before model allocation or benchmark work.
- Keep WebGPU only for explicitly supported browser operations. Preserve the
  existing 512 MiB cap on Alter-owned WebGPU buffer allocations. This is a
  stricter application-level allocation limit than 3 GB; it is not a claim
  about total device GPU memory or opaque browser/driver allocations.
- Continue to report device-wide available GPU memory as unknown. Keep the
  separate 3,000,000,000-byte selected-file cap distinct from GPU allocations.
- Do not claim browser Transformer execution, general framework support, or
  physical-GPU parity from the Dense path or software-adapter tests.

## Consequences

Native work no longer depends on CUDA/MPS availability or accelerator memory
estimates. Some previously accepted explicit GPU CLI options will fail with a
stable unsupported-backend result or be removed from user-facing help. Browser
Dense execution remains hardware-dependent, with a 512 MiB ceiling over buffers
requested through Alter's allocation tracker. Total process and device memory
remain outside that accounting boundary.

## Verification

Record the final CPU-only rejection tests, browser allocation-bound tests,
builds, and browser viewport/accessibility checks in the current engineering
memo and [execution status](../execution/STATUS.md).
