# Tasks

Status reflects repository evidence as of 2026-12-01. Detailed tasks live in the
phase folders; this file is the concise index.

## Phase 0 — discovery and experimental contract

See [phase 0](tasks/phase-0-discovery/README.md). Establish the target hardware,
reference revision, data availability, reproducible baseline, and success metric.
**Gate:** no implementation speedup claim until an equivalent workload can be
measured on the same hardware and model quality is tracked.

## Phase 1 — baseline and profile

See [phase 1](tasks/phase-1-baselines/README.md). Record per-step timing and
profile clean forward, direct draws, local attention, head estimator, gradient
assembly, synchronization, and optimizer. **Gate:** identify the top cost by
measured share and estimate its maximum possible end-to-end impact.

## Phase 2 — runtime and kernel execution

See [phase 2](tasks/phase-2-runtime/README.md). Compare existing PyTorch execution
against candidate fused/batched kernels and Rust framework backends on identical
micro-workloads. **Gate:** port only a profiled bottleneck; keep parity checks.

## Phase 3 — estimator and algorithm research

See [phase 3](tasks/phase-3-estimator/README.md). Study draw allocation, estimator
variance, reuse, and reduced-cost approximations. **Gate:** compare validation
quality at equal wall-clock and compute budgets across seeds.

## Phase 4 — end-to-end validation

See [phase 4](tasks/phase-4-validation/README.md). Combine accepted changes,
rerun the reference benchmark, publish reproducible results, and document limits.
**Gate:** report end-to-end throughput and quality, with confidence/variance and
the exact comparison boundary.

## Current priority

Phase 0 first. The checked environment has no `nvidia-smi`; it reports a Ryzen 7
5700U CPU. The README requires an NVIDIA GPU with bfloat16 for the canonical
training setup. This environment therefore cannot produce the requested
GPU-to-GPU training comparison.
