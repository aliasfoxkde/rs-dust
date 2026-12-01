# Phase 2 — runtime and kernel execution

**Status:** not started. **Depends on:** Phase 1 profile.

## Tasks

- [ ] Build one representative prototype for only the profiled bottleneck; use the
  Rust framework comparison in `../../research/rust-frameworks.md`.
- [ ] Compare framework/operator support for BF16, 2,048-token sliding causal
  attention, model instrumentation sites, custom kernels, and process collectives.
- [ ] Preserve the Python reference. Compare clean logits/loss and each estimator
  component with fixed weights, inputs, and perturbation tensors.
- [ ] Benchmark fixed draw count, shapes, hardware, warmup, and precision. Include
  memory usage and end-to-end `DUST.step`, not only kernel speed.
- [ ] Stop framework port work if the measured bottleneck lies elsewhere or the
  representative component does not improve meaningfully.

## Completion criteria

Prototype has correctness/parity evidence, reproducible measurements, and an
explicit decision on whether to expand the port. No full rewrite is authorized by
this phase's research task alone.
