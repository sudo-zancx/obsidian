# Apple Silicon M5 Max Tuning Guide

## Memory Footprint Breakdown (`Qwen4-35B-A3B-NVFP4.basalt`)

| Component | Storage Format | Size (GiB) | Residency |
| :--- | :--- | :---: | :--- |
| Routed Experts (40 layers x 256) | NVFP4 (`BlockNvfp4`, 36 B / 64 elems) | 16.88 | GPU Wired (zero-copy mmap) |
| Dense Projections (`dense_i8`) | Row-quantized INT8 + FP32 scales | 1.32 | GPU Wired (zero-copy mmap) |
| Token Embeddings (`token_embd`) | GGML `Q8_0` | 0.50 | GPU Wired (zero-copy mmap) |
| Output Head (`head_i8`) | Row-quantized INT8 + FP32 scales | 0.47 | GPU Wired (zero-copy mmap) |
| Hyper-Connections (`hc_fp8`) | E4M3FN FP8 + BF16 scales | 0.33 | GPU Wired (zero-copy mmap) |
| Norms, Biases, Routers (`dense`) | FP32 / BF16 / FP16 | 0.12 | GPU Wired (zero-copy mmap) |
| DFlash2 Drafter (`dflash2`) | Q8_0 + BF16 (5 layers + codebooks) | 0.51 | GPU / Shared |
| PLE Table (`per_layer_token_embd`) | GGML `IQ4_NL` | 10.73 | NVMe SSD + 128-256 MiB LRU |
| **Total Active GPU Weights** | | **20.13 GiB** | **100% Resident** |

## Elastic KV Cache Sizing (10 QSA Layers, 2 KV Heads, `head_dim=256`)

| KV Format | Bytes / Token (All 10 Layers) | 128K Context | 512K Context | 1M Context |
| :--- | :---: | :---: | :---: | :---: |
| **FWHT-NVFP4** (Default) | 5,760 B | 0.70 GiB | 2.81 GiB | 5.63 GiB |
| **INT8** | 10,400 B | 1.27 GiB | 5.08 GiB | 10.16 GiB |
| **FP16** | 20,480 B | 2.50 GiB | 10.00 GiB | 20.00 GiB |

## Raising macOS Wired GPU Memory Limit

By default, macOS caps `iogpu.wired_limit_mb` at roughly 75% of total Unified Memory (~27 GB on a 36 GB MacBook Pro, ~36 GB on a 48 GB MacBook Pro). Raising the limit gives comfortable breathing room for long contexts:

- **36 GB M5 Max (30 GB wired cap):**
  ```bash
  sudo sysctl iogpu.wired_limit_mb=30720
  ```
- **48 GB M5 Max (40 GB wired cap):**
  ```bash
  sudo sysctl iogpu.wired_limit_mb=40960
  ```

This setting resets automatically on reboot.
