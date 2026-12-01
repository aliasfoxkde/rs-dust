# Phase 0 — discovery and experimental contract

**Status:** open. **Owner:** project maintainer. **Depends on:** target GPU access.

## Tasks

- [ ] Record reference commit, Python/PyTorch/CUDA/driver versions, GPU model/count,
  data artifact hashes, and exact run command.
- [ ] Confirm data files exist and match the requested token budget; keep data local.
- [ ] Select one canonical workload first (recommended: one-step 1M configuration,
  population 256 for iteration, then full default population for scaling).
- [ ] Agree comparison boundary: same GPU(s), batch, model, precision, recipe, and
  draw count for implementation comparisons.
- [ ] Define separate runtime target and quality target; do not make 10× or 200× an
  acceptance criterion absent measured feasibility.

## Completion criteria

A benchmark record identifies the hardware/software, exact model and recipe,
baseline commit, data identity, timing method, and quality metric. Required target
GPU is available. A CPU-only run does not complete this phase.
