# Performance opportunities and hypotheses

## Opportunity map

| Lever | Potential | Risk / cost | Evidence needed |
| --- | --- | --- | --- |
| Lower host orchestration overhead | Usually bounded by host-time share | Small if GPU kernels dominate | Per-step CPU/GPU timeline |
| Batch compatible perturbation draws | Better device occupancy, fewer launches | Memory pressure and interference/centering semantics | Same-draw parity, memory, step timing |
| Fuse perturbation/reward/noise reductions | Fewer launches and intermediates | Custom-kernel complexity; numeric drift | Kernel parity and update parity |
| Faster attention kernels | Useful where attention dominates | Shapes, masks, dtype, and backend support | Exact attention parity and profile |
| Improve head slab estimator kernels | Potentially significant at high head draw counts | Reduction stability and slab scheduling | Component time and error tolerance |
| Adaptive per-layer draw allocation | May preserve quality with fewer draws | Changes estimator variance and reproducibility | Cosine/quality sweeps, multiple seeds |
| Reuse/low-rank/compressed perturbations | Could reduce noise generation and compute | Bias/correlation may harm estimates | Estimator analysis plus training curves |
| Reduce population or change estimator | Largest plausible algorithmic gain | Quality can regress or become unstable | Equal-compute and equal-wall-clock sweeps |
| Rust framework port | Could improve control/interop/custom kernel access | Reimplementation cost, backend maturity, parity | Representative prototype and end-to-end profile |

## Amdahl bound

If a proposed optimization accelerates a fraction `p` of update time by factor `s`,
the ideal total speedup is `1 / ((1-p) + p/s)`. For example, even a 10× faster
host path yields only about 1.11× end-to-end speedup if host work was 10% of time.
Use measured fractions before selecting a port target.

## Ranked hypotheses

1. **Measure draw cost and batching efficiency.** The default population and
   repeated forward work suggest this is the highest-priority unknown.
2. **Profile attention and head paths separately.** Both have specialized code;
   their cost depends on actual shapes and backend kernels.
3. **Try execution-level batching/fusion on one measured component.** Preserve
   random streams and estimator equations to attribute any gain.
4. **Only then evaluate Rust.** A Rust host/runtime port is justified if orchestration
   is material; custom GPU kernels are justified if device execution profiles expose
   launch or bandwidth inefficiency.
5. **Research fewer effective draws.** This is the only current plausible route to
   a genuine order-of-magnitude algorithmic change, but success must include quality.

All are hypotheses until measured on target hardware. The full profile and
acceptance tasks live in `tasks/`.
