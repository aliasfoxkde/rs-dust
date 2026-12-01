# Performance research plan

**Status:** research/planning. No Rust implementation or speedup result is claimed.

## Objective

Find a reproducible route to a large improvement in DUST training throughput
without silently changing its learning behavior. Treat 10× end-to-end improvement
as an ambitious research target, not an expectation from a language port. Treat
200× as unsubstantiated until a workload-specific measurement supports it.

## Core diagnosis

The current code runs a clean model pass, many perturbed forward evaluations, and
specialized local attention/head calculations per update. Population size is a
statistical parameter of the estimator; reducing it changes estimator noise and
possibly learning quality. Python-to-Rust translation does not remove this cost.
The most plausible order-of-magnitude path combines algorithmic query reduction
with efficient execution, not SIMD alone. See [opportunities](research/performance-opportunities.md).

## Work sequence

1. Define a canonical workload, hardware, baseline commit, and quality metric.
2. Profile a complete update and attribute costs, including launch and collective overhead.
3. Bound runtime-only opportunity with Amdahl's law before building a backend.
4. Optimize measured execution bottlenecks while preserving estimator semantics.
5. Test research changes that lower estimator queries or their cost; measure quality at equal budget.
6. Combine proven changes and rerun end-to-end multi-seed comparisons.

## Decision gates

- **Framework:** select only after a representative operator prototype shows required
  device support, custom-kernel access, parity, and measured benefit.
- **Rust port:** justify with a measured bottleneck in host orchestration, memory
  scheduling, or kernel execution. Preserve a Python reference during evaluation.
- **Estimator change:** require explicit mathematical description, deterministic
  comparison protocol, and validation quality across seeds.
- **Performance claim:** specify hardware, software versions, batch/sequence/model,
  population, precision, warmup, synchronization, repetitions, and quality result.

## Current constraints and unknowns

- Current environment: Ryzen 7 5700U, 16 logical CPUs, no `nvidia-smi` executable.
- README canonical setup: Linux, Python 3.10+, NVIDIA GPU with bfloat16; default
  DUST population 16,384 distributed over eight GPUs.
- No training data or benchmark result is present in the inspected repository.
- Actual paper implementation optimizations and original experiment hardware need
  source-level confirmation before using paper timings as a baseline.
- Runtime speedup, opportunity from batching/fusion, and query-reduction quality
  tradeoffs remain unmeasured here.

## Next action

Complete [Phase 0](tasks/phase-0-discovery/README.md) on the target GPU system;
then profile before selecting a framework or writing kernels.
