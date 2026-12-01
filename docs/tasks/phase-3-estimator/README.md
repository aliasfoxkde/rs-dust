# Phase 3 — estimator and algorithm research

**Status:** not started. **Depends on:** reproducible baseline; may begin research
prototyping after Phase 0, but acceptance requires Phase 1 measurement.

## Candidate questions

- Can per-layer draw allocations adapt to signal-to-noise or measured estimator
  variance without losing learning quality?
- Can estimates or perturbation computations be reused across updates safely?
- Do structured/low-rank or sparse perturbations retain useful DUST gradient
  alignment while cutting compute?
- Can smaller populations reach equivalent validation loss with less wall-clock?
- Can local attention or head estimates be approximated more cheaply with a
  measurable quality-cost frontier?

## Tasks

- [ ] State each method mathematically and identify estimator bias/variance changes.
- [ ] Implement each experiment behind an explicit configuration switch.
- [ ] Use fixed seeds, paired comparisons, multiple runs, and equal compute plus
  equal wall-clock views.
- [ ] Track validation-loss curves, time per update, total FLOPs/accelerator time,
  and test loss at validation-selected checkpoints.
- [ ] Keep failed experiments and their evidence in the report; remove dead code
  after the decision unless it remains a deliberate research option.

## Completion criteria

At least one candidate demonstrates a repeatable quality/throughput improvement
against the original estimator under a declared budget, or the report closes the
candidate with evidence explaining why it did not work.
