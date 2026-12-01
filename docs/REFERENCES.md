# References

## Core sources

1. Q Labs, **DUST: Pretraining Transformers Without Backpropagation**, paper and
   appendices: <https://qlabs.sh/research/dust/> and
   <https://qlabs.sh/research/dust/appendix.html>. Main source for method and results.
2. Project implementation and README: repository files `dust.py`, `model.py`,
   `baselines/backprop.py`, and `README.md`; local code is authoritative for this
   checkout's behavior.
3. Dao et al., **FlashAttention: Fast and Memory-Efficient Exact Attention with
   IO-Awareness**, NeurIPS 2022: <https://arxiv.org/abs/2205.14135>.
4. Malladi et al., **Fine-Tuning Language Models with Just Forward Passes**,
   NeurIPS 2023: <https://arxiv.org/abs/2305.17333>.
5. Sarkar et al., **Evolution Strategies at the Hyperscale** (EGGROLL):
   <https://arxiv.org/abs/2511.16652>.
6. Rust `core::simd` documentation: <https://doc.rust-lang.org/stable/core/simd/index.html>.

## Research notes

See [DUST paper](research/dust-paper.md), [related methods](research/related-methods.md),
[performance opportunities](research/performance-opportunities.md), and
[Rust frameworks](research/rust-frameworks.md).

## Citation and extraction policy

Store bibliographic metadata, links, concise paraphrases, equations needed to
explain the design, and short quotations only when exact wording matters. Do not
mirror full copyrighted articles. The article notes identify source support and
separate it from project-specific inference.
