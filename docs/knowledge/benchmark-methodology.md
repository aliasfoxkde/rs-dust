# Benchmark methodology

## Comparison classes

1. **Kernel:** one operator, fixed shapes and data, warmed up, synchronized around
   device work. Report latency distribution and correctness tolerance.
2. **Estimator component:** fixed activations/noise, same draws, same output. Time
   direct error, local attention, head, or reassembly independently.
3. **Update:** same initialized model, batch, seed/noise stream, recipe, precision,
   and world size; report step time and peak memory.
4. **Training outcome:** fixed token budget and seeds; compare quality against
   elapsed time and total compute. Report validation curve and test metric at the
   selected checkpoint.

## Required report fields

Record commit, hardware and accelerator, driver/runtime, framework/compiler
versions, thread/GPU counts, batch/sequence/model sizes, population and recipe,
precision, warmup count, measured repetitions, synchronization method, throughput,
latency distribution, peak memory, and numerical/quality result. Include raw
results or a stable data file and exact command.

## Rules for speedup claims

- Compare the same workload and hardware for implementation speedups.
- State whether speedup is a kernel, update, or end-to-end training result.
- Use synchronized timings for asynchronous accelerators; separate startup and
  compilation from steady state.
- Keep estimator draw count fixed for runtime comparisons. If draws change, label
  it an algorithm/quality tradeoff, not pure implementation speedup.
- Benchmark multiple seeds for learning quality; a single favorable run is not a
  reliable conclusion.
- Report absolute times with ratios. Apply Amdahl's law to estimate whole-step
  ceilings from the measured fraction being optimized.

## Unavailable baseline checklist

If target hardware/data is missing, document the missing prerequisites and prepare
the harness/protocol. Do not substitute a CPU run or unrelated model and present
it as the canonical training comparison.
