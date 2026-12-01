# Related methods: what may transfer to DUST

This note draws on primary papers and states transfer limits explicitly.

## FlashAttention

Dao et al. propose exact attention using IO-aware tiling to reduce transfers
between GPU high-bandwidth memory and on-chip SRAM. The paper reports workload-
specific end-to-end training gains, including 3× on GPT-2 at sequence length 1K;
that number is not a prediction for DUST. DUST uses PyTorch scaled-dot-product
attention in `model.py`, and its local estimator repeatedly invokes attention, so
attention kernel behavior is worth measuring. DUST's window masks, value-embedding
behavior, and estimator-specific tensor shapes must match before substituting a
kernel. Source: [FlashAttention](https://arxiv.org/abs/2205.14135).

## MeZO

MeZO adapts zeroth-order SGD for in-place language-model fine-tuning and focuses on
reducing optimizer memory; the authors report up to 12× memory reduction and up to
2× GPU-hour reduction on their tested fine-tuning tasks. It estimates updates by
perturbing parameters and evaluating objective changes, unlike DUST's per-token
activation perturbations and layerwise local credits. Its memory and low-rank or
parameter-efficient ideas may inform experiments, but the reported speedup is not
transferable to DUST pretraining. Source: [MeZO](https://arxiv.org/abs/2305.17333).

## EGGROLL

EGGROLL uses low-rank factorized weight perturbations to make large ES populations
more practical. Its paper describes reducing per-layer auxiliary storage from
`mn` to `r(m+n)` and perturbation cost from `O(mn)` to `O(r(m+n))`. The DUST paper
uses EGGROLL as a weight-space comparison and emphasizes DUST's token-wise virtual
population. EGGROLL is useful as an algorithmic contrast or comparison baseline,
not as a drop-in kernel fix. Source: [EGGROLL](https://arxiv.org/abs/2511.16652).

## Rust SIMD

The Rust `core::simd` API is documented as nightly-only and portable across targets;
stable Rust can use `std::arch` intrinsics for target-specific operations. SIMD
can accelerate a kernel whose arithmetic/memory pattern maps to vectors. It does
not inherently reduce DUST's draw count, transformer FLOPs, or GPU launch count.
Source: [Rust SIMD docs](https://doc.rust-lang.org/stable/core/simd/index.html).

## Synthesis

These sources support four distinct levers: GPU IO-aware kernels, lower memory
overhead, lower-cost perturbations, and vectorized kernels. Only the latter two
can directly address estimator cost, and they carry estimator-quality or workload
portability questions. Measure each lever independently before combining them.
