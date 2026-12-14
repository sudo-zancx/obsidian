# Obsidian Architecture

## Execution Model

Obsidian separates model loading, backend execution, speculative drafting, and serving into four self-contained modules:

1. **`.basalt` v2 Reader & Memory Planner (`src/core/basalt_format.cpp`, `src/core/model.cpp`)**
   - Memory-maps the `.basalt` v2 archive directly (all sections are 2 MiB aligned).
   - Separates GPU-resident weights (`19.62 GiB` for Qwen4-35B-A3B NVFP4) from the Layer-1 PLE n-gram embedding table (`10.73 GiB`, `IQ4_NL`), which is queried for only 16 hashed rows (`1,152 B/token`) via a thread-safe LRU + `pread`.

2. **Compute Backends (`include/obsidian/backend.hpp`)**
   - `CpuBackend` (`src/cpu/cpu_backend.cpp`): Full 40-layer scalar reference implementation for cross-platform testing and parity checks.
   - `MetalBackend` (`src/metal/metal_backend.mm` + `src/metal/kernels/*.metal`):
     - Zero-copy `newBufferWithBytesNoCopy` wrapping of weight sections into Apple Silicon Unified Memory.
     - Single command buffer per forward pass across all 40 layers, including GPU Radix Top-2048 QSA selection (`qsa_indexer_select_topk`) so no CPU-GPU sync ever occurs even at 1M context.
     - Tiled 32x32x32 `simdgroup_matrix` (`8x8` MMA) batched GEMM kernels (`prefill_gemm.metal`) for prompt prefill and speculative verification.

3. **DFlash2 Parallel Block-8 Speculative Drafter (`src/spec/dflash2.cpp`, `src/metal/kernels/dflash2.metal`)**
   - Taps 5 intermediate target-layer `gr_read` hidden states (`[19, 23, 27, 31, 35]`).
   - Projects taps via `fc.weight` (`[2048, 10240]` Q8_0) + `hidden_norm` into 5 sliding-window KV ring buffers (`window=2048`).
   - Drafts 7 tokens in parallel (`block=8`: 1 anchor + 7 mask tokens) through 5 transformer layers with dynamic causal conv2 (`attention_conv`, `mlp_conv`), causal GQA, shared `head_i8` top-16 log-probabilities over `mtp/draft_vocab` + context tokens, and a rank-256 predecessor/successor bilinear candidate selector.
   - Verifies all `W=8` candidate tokens in one batched Metal pass. If `out_accepted < W`, restores a compact 68 MiB pre-verify recurrent snapshot and replays only lightweight GDN/PLE/QSA indexer state steps (`~0.06 ms`), preserving bit-exact target equivalence.

4. **HTTP/1.1 + SSE API Server (`src/serve/http_server.cpp`)**
   - Exposes `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, and `/health` with exact prefix KV reuse.
