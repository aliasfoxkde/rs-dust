# DUST paper and implementation correspondence

**Primary source:** Q Labs, [DUST: Pretraining Transformers Without
Backpropagation](https://qlabs.sh/research/dust/) and its [appendix](https://qlabs.sh/research/dust/appendix.html).
Reviewed 2026-12-01. This is a paraphrased research note, not a copy of the article.

## Method in brief

**Source fact.** DUST injects independent Gaussian noise into selected layer
outputs at every token, performs forward computation, and weights each noise by
the token-level loss change. The resulting activation-space estimate is converted
to a weight update using the cached layer input. Attention internals are handled
with local attention recomputation and estimated attention-output targets; the
head uses cached logits and slab-wise recomputation. The paper calls token-wise
members a virtual population.

**Repo fact.** `dust.py` implements the flow in `DUST.step`, with chunked draw
batching, hooks that cache clean module inputs/outputs, local attention estimates,
head slabs of 256 columns, and exact linear/embedding reassembly. The repository
README describes this checkout as a minimal implementation preserving estimator
and tuned defaults while omitting execution optimizations from full experiments.

## Architecture and protocol

**Source fact.** The appendix describes an eight-layer decoder-only transformer,
width 512, eight heads, RMS normalization, rotary embeddings with normalized Q/K,
squared-ReLU MLP, no biases, local windows in three of four blocks, and value
embeddings on alternating blocks. Token/value embeddings use bfloat16 and logits
are capped. It reports a 37.7M-parameter base model. The primary experiment uses
FineWeb and a 4,096-token BPE tokenizer, batch size 8 × 2,048 tokens, and compares
DUST, EGGROLL-Transformer, and backprop under separate tuning protocols.

**Repo fact.** `GPTConfig` and `README.md` specify the architecture and supported
training commands. The default population is 16,384 across eight GPUs; smaller
populations are available. `baselines/backprop.py` provides a local baseline, but
its default optimizer settings differ from DUST's and should not be assumed to be
the paper's whole tuned comparison protocol without checking the paper and config.

## Findings relevant to performance work

- The paper reports DUST's advantage over weight-space ES as population efficiency:
  a forward pass can score perturbations across many tokens. This is not evidence
  of a 1,000× runtime speedup over ordinary backprop or over this Python code.
- The paper notes that draws are cheaper than full forwards because clean state is
  cached and only the affected suffix is recomputed. Head and attention internals
  also have specialized paths. These are central properties to retain in any port.
- The article explicitly says compute efficiency was not its focus and that orders
  of magnitude of additional compute efficiency are needed for practical use at
  current compute levels. Thus, language translation alone has no source-backed
  basis for an order-of-magnitude claim.
- The paper reports that at 1M tokens, 16k-population DUST test loss is close to
  backprop; increasing population changes quality. Lowering draws is therefore an
  algorithmic experiment, not a free implementation optimization.

## Practical implications

**Inference.** A pure Rust CPU or GPU backend may cut host overhead and allow fused
custom kernels, but a CPU implementation cannot be compared to canonical NVIDIA
training. Most tensor math already executes in PyTorch kernels; profiling must show
host overhead or kernel inefficiency is large enough for a runtime port to matter.

**Hypothesis.** The route to 10×+ likely needs query reduction or a different
estimator with comparable quality, combined with execution improvements. Measure
quality at equal wall-clock/compute and separate estimator changes from runtime
changes.

## Source links

- Paper: <https://qlabs.sh/research/dust/>
- Appendix architecture, results, and tuning: <https://qlabs.sh/research/dust/appendix.html>
- Local implementation: `dust.py`, `model.py`, `baselines/backprop.py`, `README.md`.
