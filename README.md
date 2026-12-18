# Obsidian

[![CI](https://github.com/sudo-zancx/obsidian/actions/workflows/ci.yml/badge.svg)](https://github.com/sudo-zancx/obsidian/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sudo-zancx/obsidian?include_prereleases&label=Release)](https://github.com/sudo-zancx/obsidian/releases)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![Metal](https://img.shields.io/badge/Apple%20Silicon-Metal%203.1%2B-black.svg)](src/metal)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Obsidian** is a zero-dependency C++20 and Apple Metal inference engine that runs `.basalt` v2 Mixture-of-Experts models natively on Apple Silicon Unified Memory. It maps NVFP4, INT8, FP8, Q8_0, and Vision `mmproj` weights directly from disk with 16 KiB page-aligned `newBufferWithBytesNoCopy` and zero format conversion.

Built to saturate **Apple M5 Max (36 GB and 48 GB Unified Memory)** on `Qwen4-35B-A3B` (`32.02 GiB` `.basalt` v2 pack) with:
- **100% GPU-resident MoE weights** on both 36 GB and 48 GB Macs via Layer-1 PLE NVMe-LRU streaming (`1,152 B/token`)
- **Hardware `simdgroup_matrix` MMA** for batched prefill (`T=32`), grouped NVFP4 MoE, and GPU DFlash2 drafting
- **Zero-sync GPU Radix Top-2048 QSA** + **FWHT-256 NVFP4 elastic KV cache** (up to **512K** on 36 GB, **1M** on 48 GB)
- **Hardened multi-slot HTTP/1.1 + SSE server** (OpenAI + Anthropic APIs, `/metrics`, `SIGPIPE`-safe, fuzz-tested under ASan+UBSan)

## Architecture

```mermaid
flowchart LR
    Disk[".basalt v2 Pack (32.02 GiB)"] -->|"16 KiB Zero-Copy mmap"| Metal["Unified Memory MTLBuffers (19.62 GiB)"]
    Disk -->|"1,152 B/tok NVMe-LRU"| PLE["Layer-1 PLE IQ4_NL Cache (128-256 MiB)"]
    Metal --> Core["40-Layer qwen4exp Pipeline (1 Command Buffer)"]
    PLE --> Core
    Core --> GDN["30x Gated DeltaNet (Linear Recurrence)"]
    Core --> QSA["10x QSA + GPU Radix Top-2048 + FWHT-NVFP4 KV"]
    Core --> MoE["256 NVFP4 Experts (Grouped simdgroup_matrix MMA)"]
    Core -->|"Zero-Readback GPU Taps"| DF["GPU DFlash2 Block-8 Drafter (Q8_0/BF16 MMA)"]
    DF -->|"W=8 Batched Verify + 0.06ms Replay"| Core
    Core --> Pool["Multi-Slot Prefix SessionPool (2-4 Slots)"]
    Pool --> HTTP["Hardened HTTP/1.1 + SSE Server + /metrics"]
```

## Bandwidth Roofline & Memory Budget

Per-token active weight reads for `Qwen4-35B-A3B` NVFP4 (`40` layers, `8` of `256` active routed experts):

| Component | Quant Format | Resident Size | Active Read / Token |
| :--- | :--- | ---: | ---: |
| Routed MoE Experts (`40 x 256`) | NVFP4 (`FP4 E2M1` + `UE4M3`) | 16.88 GiB | **540.2 MiB** (8/256) |
| Dense Linear Layers & Shared Expert | INT8 (`per-row FP32`) | 1.32 GiB | **1,351.7 MiB** |
| Output LM Head (`248,320 x 2,048`) | INT8 (`per-row FP32`) | 0.47 GiB | **481.3 MiB** |
| 4-Stream Hyper-Connections | FP8 (`E4M3FN`) | 0.33 GiB | **337.9 MiB** |
| Norms, Routers, GDN Conv, Indexer | BF16 / F32 | 0.12 GiB | **122.9 MiB** |
| Token Embeddings | Q8_0 | 0.50 GiB | **< 0.01 MiB** (1 row) |
| Layer-1 PLE Table (NVMe-LRU) | IQ4_NL | 0.13 - 0.25 GiB | **0.001 MiB** (16 rows) |
| **Total Active Target Weights** | | **19.62 GiB GPU** | **2.77 GiB / token** |

### Apple Silicon M5 Max Projections (Roofline-Derived)

| Hardware | Wired Budget | Prefix Slots | Max Context (NVFP4 KV) | Autoregressive Decode | + GPU DFlash2 Block-8 (Prose / Code) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **M5 Max 36 GB** (32-core, ~460 GB/s) | 22.8 GiB est. (`sysctl` 30 GB) | 2 slots | **512K** (`524,288`) | ~115 - 130 tok/s | **~170 - 240** / **~240 - 360 tok/s** |
| **M5 Max 48 GB** (40-core, ~614 GB/s) | 25.8 GiB est. (`sysctl` 40 GB) | 4 slots | **1M** (`1,048,576`) | ~150 - 175 tok/s | **~220 - 320** / **~310 - 460 tok/s** |

*Autoregressive decode estimates assume 75% to 85% effective Metal memory bandwidth over the 2.77 GiB active footprint. DFlash2 speedups scale with acceptance rate (verified live at up to `5.88 tok/round` on C++ code generation).*

### Verified Measurements (Live Apple M5 Max 36 GB Metal & CI)

Measured live on a **14-inch MacBook Pro (Apple M5 Max, 18-core CPU, 32-core GPU, 36 GB Unified Memory, 460 GB/s, macOS 26.3, `iogpu.wired_limit_mb=30720`)** running `Qwen4-35B-A3B` (`32.04 GiB` `.basalt` v2 NVFP4 pack, 100% GPU-resident):

- **Autoregressive Decode (`tg128`, `--no-dflash2`, `v0.9.0`):** **`82.9 - 83.3 tok/s`** wall-clock (`10.14 ms` GPU step = `98.6 tok/s` raw GPU, up from `70.6 tok/s` in `v0.7.2` and `50.8 tok/s` in `v0.3.0`) via fused Hyper-Connection kernels (`hc_down_inject_fused`, `hc_up_fused_mix`, `hc_write_norm_fused`), super-fused NVFP4 MoE + INT8 shared-expert down projection, 2-row-per-simdgroup INT8 GEMV, zero-copy Unified Memory logits, and 8-wide NEON fast-skip top-k sampling.
- **Zero-Cost Suffix-4gram Speculative Decode (`--no-dflash2`, `v0.9.0`):** **`87.3+ tok/s`** on short copy-and-modify code edits (`3.13 tok/round`, `0.0 ms` draft overhead), scaling higher on multi-thousand-token coding sessions.
- **GPU DFlash2 Block-8 Speculative Decode (`tg128`, `--dflash2`):** **`125.55 tok/s`** (`7.94 accepted tok/round`, `3.86x` faster than `v0.3.0`; **`103.69 tok/s`** on C++20 code generation at `6.33 tok/round`), with automatic fallback to Suffix-4gram on fine-tuned weights whose token distribution diverges from the base drafter.
- **Batched Prefill (`T=32`):** **`~258 tok/s`** steady-state GPU (`123.8 ms` per 32-token chunk; `88.5 tok/s` cold `pp512` including initial mmap page-in).
- **CPU-vs-Metal Exact Parity (`test_metal_parity nvfp4`):** Exact top-1 match on batched prefill (`57590 'Paris'`), exact top-1 match on single-token decode, and **`7/7` exact GPU DFlash2 draft token matches** vs CPU reference.
- **Zero-Xcode Runtime Metal Compilation:** Automatically compiles all 8 Metal shaders in `~2 - 4 ms` (cached) via `MTLDevice newLibraryWithSource` on CLT-only Macs when `obsidian.metallib` or `xcrun metal` is absent.
- **Native Vision (`vision/mmproj`):** Live-verified loading all 334 embedded GGUF v3 tensors (`861.0 MiB`) and encoding images through the full 27-layer `qwen3vl_merger` ViT into `[N, 2048]` visual tokens with interleaved 3D M-RoPE (`t, h, w`) for exact multi-image spatial grounding.
- **CI & Sanitizers:** 4/4 automated CI jobs on every push (`macOS Apple Silicon Metal`, `Ubuntu Linux`, `Ubuntu ASan + UBSan`, `Windows`) running 12 unit, fuzz, and stress suites with zero memory leaks or undefined behavior.

## Stability & Production Hardening

Obsidian is engineered to run unattended as a local inference daemon:
- **Zero-Crash Metal Lifecycle:** Exhaustive null-checks across all `MTLBuffer` allocations and `MTLCommandBuffer` submissions, overflow-safe elastic KV growth, and automatic pre-verify recurrent snapshot rollback on transient GPU errors.
- **Self-Healing Multi-Slot Sessions:** On any backend error, `ObsidianEngine` resets the affected KV/GDN/DFlash2 slot automatically so subsequent requests never inherit corrupted state.
- **Hardened HTTP/1.1 + SSE Server:**
  - `SIGPIPE`-safe on macOS (`SO_NOSIGPIPE` + `SIG_IGN`) and Linux (`MSG_NOSIGNAL`) so mid-stream client disconnects never kill the server.
  - Strict 64 KiB header cap (`431`), 32 MiB body cap (`413`), JSON depth-64 recursion guard (`400`), truncated-body rejection (`400`), and 30s/60s socket timeouts against slowloris hangs.
  - Concurrent bounded worker pool (`max_connections=32`, `503` backpressure) so `/health`, `/metrics`, and `/v1/models` respond in `< 1 ms` even during heavy prefills.
  - Graceful `SIGINT`/`SIGTERM` shutdown drain and full OpenAI/Anthropic parity (`stop`/`stop_sequences`, `seed`, `max_completion_tokens`, `thinking_delta` + `text_delta` SSE, `finish_reason` mapping).
- **Hardware & Container Verification:** `obsidian doctor [<model.basalt>]` checks Apple Silicon GPU family, `recommendedMaxWorkingSetSize`, `iogpu.wired_limit_mb`, and `.basalt` v2 section bounds before loading weights.

## Quick Start (macOS Apple Silicon)

### Option A: Prebuilt Release Binary
Download `obsidian-vX.Y.Z-macos-arm64.tar.gz` from [GitHub Releases](https://github.com/sudo-zancx/obsidian/releases), extract it, and run `./obsidian doctor`.

### Option B: Build from Source
Requirements: macOS 14+ on Apple Silicon, Xcode Command Line Tools (`xcode-select --install`), CMake 3.20+, and Ninja (`brew install cmake ninja`).

```bash
git clone https://github.com/sudo-zancx/obsidian.git
cd obsidian
bash tools/mac_bringup.sh
```

### Day-1 Commands

```bash
# 1. Check Apple Silicon GPU family, wired memory cap, and .basalt pack integrity
./build/obsidian doctor /path/to/Qwen4-35B-A3B-NVFP4.basalt

# 2. Verify CPU-vs-Metal parity (batched prefill, grouped MoE MMA, decode, GPU DFlash2 MMA)
./build/test_metal_parity /path/to/Qwen4-35B-A3B-NVFP4.basalt nvfp4

# 3. Run interactive generation with GPU DFlash2 speculative decoding
./build/obsidian run /path/to/Qwen4-35B-A3B-NVFP4.basalt \
    --profile 48g --kv nvfp4 --dflash2 --prompt "Explain FlashAttention in 3 bullets."

# 4. Benchmark prefill, decode, and DFlash2 acceptance
./build/obsidian-bench /path/to/Qwen4-35B-A3B-NVFP4.basalt --pp 512 --tg 128 --dflash2

# 5. Encode an image through the embedded 27-layer ViT
./build/obsidian vision /path/to/Qwen4-35B-A3B-NVFP4.basalt --image sample.ppm

# 6. Launch the multi-slot OpenAI + Anthropic compatible server
./build/obsidian serve --config configs/m5max_48gb.json
```

*(Use `configs/m5max_36gb.json` on 36 GB Macs.)*

## API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI Chat Completions API (SSE streaming, `reasoning_content`, `stop`, `seed`, timings) |
| `POST` | `/v1/messages` | Anthropic Messages API (SSE `thinking_delta` + `text_delta`, `stop_sequences`) |
| `POST` | `/v1/messages/count_tokens` | Exact BPE token count for structured message arrays |
| `GET` | `/v1/models` | Served model metadata |
| `GET` | `/health`, `/status` | Non-blocking readiness, active request count, backend, and memory plan |
| `GET` | `/metrics` | Live prefill/decode tok/s, DFlash2 acceptance, per-slot KV cache, PLE hit rate |

## Repository Layout

```text
obsidian/
├── .github/workflows/         # 4-platform CI (Metal + ASan/UBSan) & automated Release packaging
├── configs/                   # JSON presets (m5max_36gb.json, m5max_48gb.json)
├── docs/                      # Architecture, Apple Silicon tuning, and configuration guides
├── include/obsidian/          # Public C++20 headers
├── src/
│   ├── core/                  # .basalt v2 parser, config loader, model planner, BPE tokenizer, engine
│   ├── spec/                  # DFlash2 parallel block-8 speculative drafter
│   ├── vision/                # Native GGUF vision/mmproj 27-layer ViT encoder
│   ├── cpu/                   # AVX2+FMA / ARM64 NEON CPU reference backend
│   ├── metal/                 # Apple Silicon Objective-C++ runtime & 8 Metal 3.1/3.2 shader libraries
│   │   └── kernels/           # nvfp4_moe, dense_i8_fp8, gdn, qsa, ple_router, prefill_gemm, dflash2, vision
│   ├── serve/                 # Hardened zero-dependency HTTP/1.1 + SSE server
│   ├── main.cpp               # `obsidian` CLI (`doctor`, `inspect`, `vision`, `run`, `serve`)
│   └── bench.cpp              # `obsidian-bench` throughput and acceptance benchmark
├── tests/                     # 12 unit/SIMD/pool/vision/fuzz/integrity tests + Metal parity suite
└── tools/                     # Apple Silicon bring-up & launch helpers
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Apple Silicon M5 Max Tuning Guide](docs/apple-silicon.md)
- [Configuration Reference](docs/configuration.md)
- [Contributing Guidelines](CONTRIBUTING.md)

## Credits

Obsidian builds on the `.basalt` v2 container format and `qwen4exp` architecture from **Basalt**, GGML quantization block formats (`Q8_0`, `IQ4_NL`, GGUF v3) from **ggml / llama.cpp**, and the **DFlash2** parallel block speculative drafting architecture. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
