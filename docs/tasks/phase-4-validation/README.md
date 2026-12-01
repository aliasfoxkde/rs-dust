# Phase 4 — end-to-end validation

**Status:** not started. **Depends on:** accepted Phase 2 and/or Phase 3 results.

## Tasks

- [ ] Combine accepted changes on a clean branch while preserving a reference path.
- [ ] Run the agreed training protocol and at least three seeds where budget permits.
- [ ] Report absolute tokens/sec, step time, total wall-clock, memory, validation
  curves, selected test loss, and compute budget.
- [ ] Separate speedup from quality tradeoff and identify workload-specific limits.
- [ ] Update `PLANNING.md`, benchmark report, source notes, and task statuses; link
  final conclusions from `HISTORY.md`.

## Completion criteria

Another engineer can reproduce the measured comparison from the recorded commit,
commands, environment, data identity, and benchmark protocol. Claims are limited to
the tested hardware and workloads.
