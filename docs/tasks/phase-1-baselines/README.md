# Phase 1 — baseline and profile

**Status:** queued behind Phase 0. **Depends on:** Phase 0 complete.

## Tasks

- [ ] Warm up and measure clean forward and evaluation separately.
- [ ] Instrument a full `DUST.step`; split direct estimates by layer family, local
  attention by kind, head error, reassembly, collectives, and optimizer.
- [ ] Capture accelerator timeline, launch count, utilization, memory peak, and
  host-side time. Synchronize around accelerator timing boundaries.
- [ ] Repeat enough times to report median and spread; preserve exact command and
  raw measurements under `docs/benchmarks/`.
- [ ] Estimate Amdahl ceiling for host work and each proposed kernel target.
- [ ] Record backprop baseline only as a separate algorithm comparison, not a
  same-estimator runtime baseline.

## Completion criteria

The dominant cost is supported by a profile and component timings. The profile
explains what percentage of update time each optimization could affect.
