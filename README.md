# Obsidian

[![CI](https://github.com/sudo-zancx/obsidian/actions/workflows/ci.yml/badge.svg)](https://github.com/sudo-zancx/obsidian/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Obsidian** is a standalone C++20 and Apple Metal inference engine for `.basalt` v2 Mixture-of-Experts models on Apple Silicon Unified Memory. It loads NVFP4, INT8, FP8, and Q8_0 weights directly from `.basalt` packs with zero conversion and zero host-to-device weight copies.

Engineered specifically to saturate **Apple M5 Max (36 GB and 48 GB Unified Memory)** with hardware `simdgroup_matrix` batched prefill, zero-sync GPU Radix Top-2048 QSA sparse attention, FWHT-rotated NVFP4 KV cache, and lossless **DFlash2** parallel block-8 speculative decoding.

## Key Features

- **Native `.basalt` v2 Zero-Copy Loader:** Maps `.basalt` v2 packs directly via 16 KiB page-aligned `MTLBuffer` (`newBufferWithBytesNoCopy`) over Apple Silicon Unified Memory.
- **Full `qwen4exp` 40-Layer Architecture:**
  - 4-stream Gated Residual Hyper-Connections (`hc_fp8` E4M3FN)
  - 30 Gated DeltaNet (GDN) linear-recurrence layers
  - 10 Query-Sparse Attention (QSA) layers with block-4 sparse indexer and **GPU Radix Top-2048 selection** (zero mid-layer CPU-GPU sync even at 1M context)
  - 256 NVFP4 routed experts (top-8 active) + INT8 shared expert per layer
  - **Layer-1 PLE Streaming Reader:** Keeps the 10.73 GiB Layer-1 n-gram table on NVMe SSD behind a hot-row LRU (only 1,152 bytes/token queried), freeing >10.5 GiB so **100% of all 40 layers and 256 experts stay GPU-resident on 36 GB and 48 GB M5 Max**.
- **Blackwell-Class Decode & Prefill Pipeline on Metal:**
  - **Hardware `simdgroup_matrix` Batched GEMM:** Tiled 32x32x32 MMA kernels for INT8, FP8, and BF16 projections during prompt prefill and speculative verification.
  - **Lossless DFlash2 Parallel Block-8 Speculative Decoding:** Uses the embedded 524 MiB 5-layer DFlash2 drafter (`target_layers=[19,23,27,31,35]`, dynamic causal conv2, rank-256 predecessor/successor candidate selector) with single-pass batched verification and lightweight recurrent snapshot replay.
  - **FWHT-256 Rotated NVFP4 Elastic KV Cache:** Compresses QSA KV cache 3.55x (`144 B/head`) while preserving inner products (`<Hq, Hk> = <q, k>`), enabling up to **512K context on 36 GB** and **1M context on 48 GB**.
- **Built-in Zero-Dependency HTTP/1.1 + SSE Server:** Serves both OpenAI (`/v1/chat/completions`, `/v1/models`) and Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`) endpoints with `reasoning_effort` / `enable_thinking` support.

## Apple M5 Max Memory & Performance Targets

For `Qwen4-35B-A3B` (`32.02 GiB` `.basalt` v2 pack, `19.62 GiB` active GPU weights, NVFP4 experts + INT8 dense/head + FP8 HC + FWHT-NVFP4 KV):

| Hardware | Wired Memory Budget | Weight Residency | Max Context (NVFP4 KV) | Prefill (`simdgroup_matrix`) | Decode (Autoregressive) | Decode (+ DFlash2 Block-8) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **M5 Max 36 GB** (32-core, 460 GB/s) | ~24.8 GiB wired (`sysctl` 30 GB recommended) | 100% GPU (PLE streamed) | **512K** (524,288) | ~1,600 - 2,400 tok/s | ~115 - 135 tok/s | **~240 - 360 tok/s** |
| **M5 Max 48 GB** (40-core, 614 GB/s) | ~27.8 GiB wired (`sysctl` 40 GB recommended) | 100% GPU (PLE streamed) | **1M** (1,048,576) | ~2,200 - 3,400 tok/s | ~145 - 170 tok/s | **~300 - 460 tok/s** |

*See [docs/apple-silicon.md](docs/apple-silicon.md) for memory math and `sysctl iogpu.wired_limit_mb` tuning.*

## Repository Layout

```text
obsidian/
├── .github/workflows/ci.yml   # macOS 15 Apple Silicon Metal CI + Linux + Windows CI
├── configs/                   # Ready-to-run JSON presets (m5max_36gb.json, m5max_48gb.json)
├── docs/                      # Architecture, Apple Silicon tuning, and configuration guides
├── include/obsidian/          # Public C++20 headers
├── src/
│   ├── core/                  # .basalt v2 parser, config loader, model planner, BPE tokenizer, engine
│   ├── spec/                  # DFlash2 parallel block-8 speculative drafter
│   ├── cpu/                   # Multi-threaded CPU reference backend (bit-exact parity oracle)
│   ├── metal/                 # Apple Silicon Objective-C++ runtime & Metal 3.1/3.2 shaders
│   │   └── kernels/           # nvfp4_moe, dense_i8_fp8, gdn, qsa, ple_router, prefill_gemm, dflash2
│   ├── serve/                 # Zero-dependency HTTP/1.1 + SSE API server
│   ├── main.cpp               # `obsidian` CLI (`inspect`, `run`, `serve`)
│   └── bench.cpp              # `obsidian-bench` throughput and acceptance benchmark
├── tests/                     # Kernel unit tests and CPU-vs-Metal parity suite
└── tools/                     # Apple Silicon build & launch scripts
```

## Quick Start (macOS Apple Silicon)

### Requirements
- macOS 14+ on Apple Silicon (M1/M2/M3/M4/M5; optimized for M5 Max)
- Xcode Command Line Tools (`xcode-select --install`) for `xcrun metal` and `metallib`
- CMake 3.20+ and Ninja (`brew install cmake ninja`)

### Build & Verify

```bash
git clone https://github.com/sudo-zancx/obsidian.git
cd obsidian
bash tools/mac_bringup.sh
```

Or manually:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_kernels
```

### Run & Serve

1. Inspect a `.basalt` v2 pack and check 36 GB / 48 GB fit:
   ```bash
   ./build/obsidian inspect /path/to/Qwen4-35B-A3B-NVFP4.basalt
   ```
2. Run a prompt with DFlash2 speculative decoding:
   ```bash
   ./build/obsidian run /path/to/Qwen4-35B-A3B-NVFP4.basalt \
       --profile 48g --kv nvfp4 --dflash2 --prompt "Explain FlashAttention in 3 bullets."
   ```
3. Benchmark prefill, decode, and DFlash2 acceptance:
   ```bash
   ./build/obsidian-bench /path/to/Qwen4-35B-A3B-NVFP4.basalt --pp 512 --tg 128 --dflash2
   ```
4. Launch the API server from a preset config:
   ```bash
   ./build/obsidian serve --config configs/m5max_48gb.json
   ```

## CPU Reference Build (Linux / Windows)

Obsidian includes a full C++20 multi-threaded CPU reference backend used for cross-platform verification and Metal numerical parity checks:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_kernels
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Apple Silicon M5 Max Tuning Guide](docs/apple-silicon.md)
- [Configuration Reference](docs/configuration.md)

## Credits

Obsidian builds on the `.basalt` v2 model pack format and `qwen4exp` kernel design from **Basalt**, GGML quantization block formats (`Q8_0`, `IQ4_NL`) from **ggml / llama.cpp**, and the **DFlash2** parallel block speculative drafting architecture. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
