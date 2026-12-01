# Codebase map and invariants

## Entrypoints

- `dust.py`: estimator recipes, hooks/caches, direct activation perturbations,
  specialized head and attention-internal estimates, gradient reassembly, SGD,
  data loading, evaluation, and CLI.
- `model.py`: decoder-only GPT, RMSNorm, rotary embeddings, sliding causal
  attention, squared-ReLU MLP, value embeddings, residual mix, capped logits.
- `baselines/backprop.py`: same model/data protocol with SGD backpropagation.
- `prepare_data.py`: FineWeb token data preparation; `tokenizer/` stores the fixed
  BPE tokenizer and optional training recipe.
- `README.md`: canonical install and experiment commands.

## Update flow

`DUST.step` performs: clean capture → direct-loss output estimates for projection,
MLP, and embedding sites → attention-output targets → head-slab estimate → local
attention-internal estimates → exact linear/embedding reassembly → distributed
averaging and normalization → SGD update. Consult `dust.py` for the authoritative
operation order and code details.

## Estimator invariants to preserve or explicitly revise

- `Recipe` draw counts are draws per update; population counts direct-loss draws,
  while head and local attention draws are additional work.
- `nrep` groups perturbations in a vectorized/repeated forward batch. Valid draw
  counts must divide by `world * nrep`; supported world sizes are also constrained
  by the batch and head slab allocation checks.
- Direct errors use clean-minus-perturbed token loss, chunk centering when `nrep`
  exceeds one, and division by noise scale and draw count.
- The head estimator perturbs cached logits in 256-column slabs and uses a
  specialized partition recomputation.
- Local attention credit includes causal-window limits and `gamma` decay; query
  credit is handled differently from key/value/gate/value-embedding credit.
- Embedding reassembly is scatter-add by token ID; linear weight reassembly is an
  outer-product reduction over batch and time.
- Distributed averaging and valid-token normalization are part of the update.
- Model dimensions/default architecture and padding are specified in `GPTConfig`
  and `GPT`; do not infer these from a generic GPT implementation.

## Existing optimization surfaces

The Python implementation already batches draws (`nrep`), caches the clean pass,
recomputes from layer-specific sites, specializes local attention credit, and
recomputes head loss by vocabulary slab. These features mean a proposed port should
compare against this implementation, not a naïve per-draw full model rerun.
