# Rust-first ML framework options for DUST

**Checked:** 2026-12-01. This note compares Candle, Burn, and `tch-rs` as Rust implementation bases for this repository, with Tinygrad as a non-Rust systems comparator. Sources below are official project documentation or source repositories.

## What DUST needs

DUST is a forward-only optimizer: it makes repeated transformer forward evaluations with injected perturbations, caches selected activations, forms reward-weighted estimates, and averages updates across workers. The current model uses BF16, 2,048-token sequences, causal sliding-window attention, RMSNorm, rotary embeddings, and value embeddings; the documented large run uses eight GPUs. A useful Rust base therefore needs correct tensor/autograd-free execution, efficient attention and matmul, custom operation/kernel seams, explicit per-device placement, and practical multi-GPU collectives. Autograd is not a requirement for the DUST path (though a backprop baseline could retain it).

## Comparison

| Option | Attention and CUDA | Custom kernels | Multi-GPU | Fit for DUST |
|---|---|---|---|---|
| **Candle** | CUDA feature, BF16-capable tensor API, and a dedicated FlashAttention v2 crate. | `CustomOp` supports custom forward and backward behavior; repo includes CUDA custom-op example and a Rust cuTile JIT kernel path (new CUDA/toolchain requirements). | No general DDP abstraction was found in the official sources reviewed, but the Candle repo has a multi-process Llama tensor-parallel example using NCCL and custom all-reduce. | **Best near-term fit** for a native Rust forward-only port: compact tensor API, direct custom-op boundary, and a demonstrated NCCL pattern. DUST still needs its own process launch, perturbation scheduling, and collectives. |
| **Burn** | Current 0.22 supports CUDA, ROCm, WGPU, Metal, Vulkan and CPU via backend features; native attention has causal options and CubeCL kernel work includes FlashAttention. | CubeCL lets Rust-authored kernels target multiple backends; backend extensions can add operations. Custom backward behavior is explicit, which is useful but not needed for DUST. | Current distributed collectives and DDP strategy exist. Burn 0.22 migration docs state CubeCL all-reduce currently requires CUDA. | Strongest integrated framework if DUST should grow into a reusable cross-backend Rust training project. More framework/backend abstraction than this small specialized algorithm needs; validate exact attention-mask semantics and kernel behavior for DUST's local causal windows. |
| **tch-rs / LibTorch** | Rust bindings to PyTorch C++; can use the broad LibTorch CUDA operator set and device-index selection. Current upstream README documents CUDA detection and device selection. | Custom CUDA operators are possible through the LibTorch C++ extension route, but this crosses into C++/build integration rather than a Rust-native kernel API. | PyTorch has distributed/CUDA ecosystem, but `tch-rs` itself is bindings, not a Rust DDP orchestration layer. The Rust API exposes CUDA device count and indexed devices; multi-process and reduction glue must be verified/implemented. | Easiest conceptual mapping from this Python/PyTorch code and likely easiest reuse of attention semantics, but highest dependency/build coupling to a matching LibTorch distribution. Keeps the implementation Rust at the outer layer, not the compute stack. |
| **Tinygrad (comparator)** | Python framework with CUDA/NV and other runtimes; visible compiler/IR, fusion/JIT, and attention/model examples in project docs. | Especially hackable compiler and lowering pipeline; users can inspect generated code and scheduling. | Official project CI includes multi-GPU benchmarks and sharded Llama runs. | Useful comparator for exposing a compact end-to-end compiler and multi-GPU strategy. It is Python, so it does not satisfy a Rust-first implementation goal. |

## Evidence and caveats by project

### Candle

- Official README describes CUDA support (`cuda` feature), optional cuDNN, `candle-flash-attn` as a FlashAttention v2 layer, `candle-kernels` for CUDA kernels, and an opt-in cuTile path for Rust-authored JIT CUDA kernels: [Candle README](https://github.com/huggingface/candle/blob/main/README.md).
- The installation guide documents CUDA build prerequisites and compute-capability configuration. cuTile has a notably higher floor: Rust 1.89+, CUDA 13.2+, r580 driver, clang/libclang, and `tileiras` at runtime: [Candle installation guide](https://github.com/huggingface/candle/blob/main/candle-book/src/guide/installation.md).
- Candle's official custom-ops example implements an operation with CPU and CUDA forward paths and demonstrates launching a custom CUDA kernel from a `CustomOp`: [custom-ops example](https://github.com/huggingface/candle/blob/main/candle-examples/examples/custom-ops/main.rs).
- The official multi-process Llama example uses `cudarc::nccl`, sharded variable loading, and an `all_reduce` custom op: [multi-process model source](https://github.com/huggingface/candle/blob/main/candle-examples/examples/llama_multiprocess/model.rs). This proves a workable example pattern, not a turnkey/general training API. Its source also labels its `Send`/`Sync` treatment of NCCL as unsafe for general use; do not copy that concurrency shortcut without redesign.
- Caveat: Candle models represent tensor ops directly, so this repository's PyTorch hooks (used to cache and alter module outputs) would need to become explicit model/DUST instrumentation points. Candle's multi-GPU example is tensor parallelism, whereas DUST currently replicates the same batch on each rank and averages perturbation-derived updates; only its NCCL collective and process setup are reusable.

### Burn

- Burn 0.22 is a Rust deep-learning framework with backend-selected tensors, autodiff, neural-network layers, and CUDA/ROCm/Metal/Vulkan/WebGPU/WGPU/CPU execution. CUDA and other backends are explicitly selected via features: [Burn crate documentation](https://burn.dev/docs/burn/index.html).
- Its custom CubeCL kernel guide shows a fused kernel authored in Rust and compiled for the chosen CubeCL runtime; backend extensions provide a public operation seam: [custom CubeCL kernel guide](https://burn.dev/books/burn/advanced/backend-extension/custom-cubecl-kernel.html), [backend extension guide](https://burn.dev/books/burn/advanced/backend-extension/index.html).
- The current Burn migration guide documents built-in distributed collectives and `ExecutionStrategy::ddp`; it says CubeCL all-reduce currently requires CUDA: [Burn 0.22 migration guide](https://burn.dev/books/burn/migrating-to-0.22.html). Burn's 0.21 release describes differentiable collectives and reports CUDA all-reduce improvements, while noting distributed foundations were still being developed at that release: [Burn 0.21 release](https://burn.dev/blog/release-0.21.0/).
- Attention support includes causal SDPA semantics; recent official release notes describe FlashAttention kernel generation through CubeCL: [attention options API](https://burn.dev/docs/burn/backend/backend/ops/struct.AttentionModuleOptions.html), [Burn 0.20 release](https://burn.dev/blog/release-0.20.0/).
- Caveat: DUST's “local causal window” is a nonstandard mask shape and the shown attention API's listed options establish causal masking, not necessarily arbitrary sliding-window semantics. Confirm support or construct the mask and benchmark the resulting kernel. Burn's training learner assumes conventional dataset/validation training; DUST would need a custom loop.

### tch-rs / LibTorch

- `tch-rs` identifies itself as Rust bindings for PyTorch's C++ API. Its README demonstrates CUDA-aware tensors, `Device::cuda_if_available()`, VarStore training, and safetensors loading: [tch-rs repository](https://github.com/LaurentMazare/tch-rs).
- The repository has a straightforward CUDA availability/device-count API in its CUDA wrapper: [CUDA wrapper source](https://github.com/LaurentMazare/tch-rs/blob/main/src/wrappers/device.rs). PyTorch's official tutorial documents custom C++/CUDA operators, indicating the established extension path if an op is missing: [PyTorch custom C++/CUDA operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html).
- Caveat: `tch-rs` tracks LibTorch and its README discusses version/library-loading configuration. CUDA build/deployment therefore depends on compatible LibTorch, CUDA, and environment setup. PyTorch distributed examples and C++ operator instructions do not imply `tch-rs` offers a ready-made Rust DDP interface. Avoid assuming Python's forward hooks/autocast/distributed APIs have one-to-one ergonomic Rust equivalents.

### Tinygrad as comparator

- Tinygrad's official README describes its tensor/autograd, IR compiler, fusion/lowering, and JIT stack and lists CUDA/NVIDIA and other accelerators: [Tinygrad README](https://github.com/tinygrad/tinygrad).
- Its runtime docs distinguish NVIDIA CUDA/NV compiler paths and list runtime requirements: [Tinygrad runtime guide](https://github.com/tinygrad/tinygrad/blob/master/docs/runtime.md).
- The official CI workflow runs multi-GPU benchmarks including 4-GPU Llama and 6-GPU training cases: [multi-GPU benchmark workflow](https://github.com/tinygrad/tinygrad/blob/master/.github/workflows/benchmark.yml).
- Tinygrad is Python, not Rust. Treat it as a reference for compact compiler/runtime architecture and multi-GPU evidence, not as a language-compatible candidate.

## Recommendation

Start a Rust DUST port on **Candle** if the goal is to implement the current algorithm with the least new framework machinery. Candle has the clearest combination of a low-level tensor API, a documented custom-op/kernel seam, transformer attention support, and an official NCCL multi-process example. Keep the first port explicit: write model forward operations so DUST can capture/jitter the named sites directly; use one process per GPU, identical input batch per rank, independent rank-seeded perturbations, and NCCL reduction for accumulated parameter updates. Compare logits/losses against the Python implementation before tuning performance.

Choose **Burn** instead if backend portability or a framework-level distributed training API is a first-order objective. It now has integrated collectives and DDP facilities plus CubeCL custom kernels, but DUST's custom estimator loop and sliding-window/value-embedding attention mean the standard supervised learner is not the implementation path. Candle's documented NCCL path is a smaller conceptual jump for this specific replicated-batch estimator.

Choose **tch-rs** if keeping PyTorch/LibTorch operator parity outweighs avoiding the C++ runtime dependency. This is the lowest semantic rewrite but least Rust-native compute path. In all cases, benchmark the exact 2,048-token BF16 workload, because framework-level feature lists do not establish performance parity for DUST's repeated forward draws.
