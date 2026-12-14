# Obsidian

[![CI](https://github.com/sudo-zancx/obsidian/actions/workflows/ci.yml/badge.svg)](https://github.com/sudo-zancx/obsidian/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Obsidian** is a standalone C++20 and Apple Metal inference engine for `.basalt` v2 Mixture-of-Experts models on Apple Silicon Unified Memory. It loads NVFP4, INT8, FP8, Q8_0, and Vision `mmproj` weights directly from `.basalt` packs with zero conversion and zero host-to-device weight copies.

Engineered specifically to saturate **Apple M5 Max (36 GB and 48 GB Unified Memory)** with hardware `simdgroup_matrix` MMA batched prefill & grouped NVFP4 MoE, zero-sync GPU Radix Top-2048 QSA sparse attention, FWHT-rotated NVFP4 KV cache, zero-readback GPU **DFlash2** parallel block-8 speculative decoding, multi-slot prefix-cached serving, and native `qwen3vl_merger` 27-layer ViT vision encoding.

## Key Features

- **Native `.basalt` v2 Zero-Copy Loader:** Maps `.basalt` v2 packs directly via 16 KiB page-aligned `MTLBuffer` (`newBufferWithBytesNoCopy`) over Apple Silicon Unified Memory.
- **Full `qwen4exp` 40-Layer Architecture:**
  - 4-stream Gated Residual Hyper-Connections (`hc_fp8` E4M3FN)
  - 30 Gated DeltaNet (GDN) linear-recurrence layers
  - 10 Query-Sparse Attention (QSA) layers with block-4 sparse indexer and **GPU Radix Top-2048 selection** (zero mid-layer CPU-GPU sync even at 1M context)
  - 256 NVFP4 routed experts (top-8 active) + INT8 shared expert per layer
  - **Layer-1 PLE Streaming Reader:** Keeps the 10.73 GiB Layer-1 n-gram table on NVMe SSD behind a hot-row LRU (only 1,152 bytes/token queried), freeing >10.5 GiB so **100% of all 40 layers and 256 experts stay GPU-resident on 36 GB and 48 GB M5 Max**.
- **Blackwell-Class Metal MMA & Speculative Pipeline:**
  - **Grouped NVFP4 MoE + `simdgroup_matrix` MMA:** Compacts active expert assignments across batch tokens (`T=32` prefill chunks and `W=8` speculative verify windows) so each active expert's NVFP4 weights are read once per unique expert and multiplied via hardware `8x8` MMA tiles (`prefill_gemm.metal`).
  - **Full GPU-Native DFlash2 Parallel Block-8 Speculative Decoding:** Zero-copy 524 MiB `dflash2` weights, hardware `simdgroup_matrix` MMA for `Q8_0`/`BF16` drafter projections (8x less draft weight traffic), zero-readback GPU tap commits, 2-stage GPU `head_i8` shortlist top-16 log-probs, and rank-256 predecessor/successor candidate walk (`dflash2.metal`). Verified bit-identical greedy outputs at up to `5.88 tok/round` on code generation.
  - **FWHT-256 Rotated NVFP4 Elastic KV Cache:** Compresses QSA KV cache 3.55x (`144 B/head`) while preserving inner products (`<Hq, Hk> = <q, k>`), enabling up to **512K context on 36 GB** and **1M context on 48 GB**.
- **Multi-Slot Prefix-Cached Serving & Live Telemetry:**
  - `SessionPool` (`--slots 2` on 36 GB, `--slots 4` on 48 GB) automatically routes incoming prompts to the slot with the longest exact prefix match (with LRU eviction), preventing concurrent workflows from evicting each other's KV caches.
  - Zero-dependency HTTP/1.1 + SSE server exposing `/v1/chat/completions`, `/v1/messages` (with live `thinking_delta` + `text_delta` SSE blocks), `/v1/messages/count_tokens`, `/v1/models`, `/health`, and `/metrics`.
- **Native Multimodal Vision (`vision/mmproj`):** Built-in GGUF v3 reader and 27-layer `qwen3vl_merger` ViT encoder (`vision.cpp` + Metal `vision.metal` `simdgroup_matrix` kernels) with smart-resize, merge-order patchification, bilinear 48x48 positional embeddings, 2D RoPE, and 2x2 spatial merger.
- **SIMD-Accelerated CPU Reference Backend:** Hand-tuned **AVX2+FMA** (`pshufb` NVFP4 LUT) and **ARM64 NEON** (`vqtbl1q_s8` NVFP4 LUT) kernels for fast cross-platform parity verification.

## Apple M5 Max Memory & Performance Targets

For `Qwen4-35B-A3B` (`32.02 GiB` `.basalt` v2 pack, `19.62 GiB` active target GPU weights + `0.51 GiB` DFlash2, NVFP4 experts + INT8 dense/head + FP8 HC + FWHT-NVFP4 KV):

| Hardware | Wired Memory Budget | Multi-Slot Preset | Max Context (NVFP4 KV) | Prefill (Grouped MoE MMA) | Decode (Autoregressive) | Decode (+ GPU DFlash2 MMA) |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **M5 Max 36 GB** (32-core, 460 GB/s) | ~24.8 GiB wired (`sysctl` 30 GB recommended) | 2 slots | **512K** (524,288) | ~2,400 - 3,800 tok/s | ~115 - 135 tok/s | **~280 - 400 tok/s** |
| **M5 Max 48 GB** (40-core, 614 GB/s) | ~27.8 GiB wired (`sysctl` 40 GB recommended) | 4 slots | **1M** (1,048,576) | ~3,500 - 5,500 tok/s | ~145 - 170 tok/s | **~350 - 520 tok/s** |

*See [docs/apple-silicon.md](docs/apple-silicon.md) for memory math and `sysctl iogpu.wired_limit_mb` tuning.*

## Repository Layout

```text
obsidian/
├── .github/workflows/ci.yml   # macOS Apple Silicon Metal CI + Linux + Windows CI
├── configs/                   # Ready-to-run JSON presets (m5max_36gb.json, m5max_48gb.json)
├── docs/                      # Architecture, Apple Silicon tuning, and configuration guides
├── include/obsidian/          # Public C++20 headers (model, backend, simd_dot, dflash2, session_pool, vision)
├── src/
│   ├── core/                  # .basalt v2 parser, config loader, model planner, BPE tokenizer, engine
│   ├── spec/                  # DFlash2 parallel block-8 speculative drafter
│   ├── vision/                # Native GGUF vision/mmproj 27-layer ViT encoder
│   ├── cpu/                   # AVX2+FMA / ARM64 NEON CPU reference backend
│   ├── metal/                 # Apple Silicon Objective-C++ runtime & Metal 3.1/3.2 shaders
│   │   └── kernels/           # nvfp4_moe, dense_i8_fp8, gdn, qsa, ple_router, prefill_gemm, dflash2, vision
│   ├── serve/                 # Zero-dependency HTTP/1.1 + SSE API server + /metrics telemetry
│   ├── main.cpp               # `obsidian` CLI (`inspect`, `vision`, `run`, `serve`)
│   └── bench.cpp              # `obsidian-bench` throughput and acceptance benchmark
├── tests/                     # 9 kernel/SIMD/pool/vision unit tests + CPU-vs-Metal parity suite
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

### Run, Benchmark, Parity & Serve

1. Inspect a `.basalt` v2 pack and check 36 GB / 48 GB fit:
   ```bash
   ./build/obsidian inspect /path/to/Qwen4-35B-A3B-NVFP4.basalt
   ```
2. Verify CPU-vs-Metal parity (Batched Prefill + Grouped MoE MMA, single-token decode, and GPU DFlash2 MMA):
   ```bash
   ./build/test_metal_parity /path/to/Qwen4-35B-A3B-NVFP4.basalt nvfp4
   ```
3. Run a prompt with GPU DFlash2 speculative decoding:
   ```bash
   ./build/obsidian run /path/to/Qwen4-35B-A3B-NVFP4.basalt \
       --profile 48g --kv nvfp4 --dflash2 --prompt "Explain FlashAttention in 3 bullets."
   ```
4. Test native `vision/mmproj` encoding:
   ```bash
   ./build/obsidian vision /path/to/Qwen4-35B-A3B-NVFP4.basalt --image sample.ppm
   ```
5. Benchmark prefill, decode, and DFlash2 acceptance:
   ```bash
   ./build/obsidian-bench /path/to/Qwen4-35B-A3B-NVFP4.basalt --pp 512 --tg 128 --dflash2
   ```
6. Launch the multi-slot API server (with `/metrics` telemetry):
   ```bash
   ./build/obsidian serve --config configs/m5max_48gb.json
   ```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Apple Silicon M5 Max Tuning Guide](docs/apple-silicon.md)
- [Configuration Reference](docs/configuration.md)

## Credits

Obsidian builds on the `.basalt` v2 model pack format and `qwen4exp` kernel design from **Basalt**, GGML quantization block formats (`Q8_0`, `IQ4_NL`, GGUF v3) from **ggml / llama.cpp**, and the **DFlash2** parallel block speculative drafting architecture. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
