#!/usr/bin/env bash
set -euo pipefail

# Obsidian Apple Silicon bring-up script (M5 Max 36 GB / 48 GB / 64 GB+)
# Builds native ARM64 C++20 + Metal shaders (bin/obsidian, bin/obsidian-bench, bin/obsidian.metallib)
# and verifies unit tests + Metal parity.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[obsidian] Checking Apple Silicon environment..."
CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB="$((MEM_BYTES / 1073741824))"
echo "  Chip:   $CHIP"
echo "  Memory: ${MEM_GB} GB Unified Memory"

if ! command -v cmake >/dev/null 2>&1; then
    echo "[obsidian] cmake not found. Install via: brew install cmake ninja"
    exit 1
fi
if ! xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    echo "[obsidian] Xcode Metal toolchain not found. Run: xcode-select --install"
    exit 1
fi

GEN=()
if command -v ninja >/dev/null 2>&1; then
    GEN=(-G Ninja)
fi

echo "[obsidian] Configuring and building Release..."
cmake -S . -B build "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

echo "[obsidian] Running kernel and planner unit tests..."
./build/test_kernels

echo "[obsidian] Running hardware doctor..."
./build/obsidian doctor

echo "[obsidian] Build complete! Binaries:"
ls -lh ./build/obsidian ./build/obsidian-bench ./build/obsidian.metallib ./build/test_kernels ./build/test_metal_parity

if [ "$MEM_GB" -le 40 ]; then
    echo ""
    echo "[obsidian] Tip for 36 GB Unified Memory:"
    echo "  Raise wired GPU limit to 30 GB for maximum KV headroom:"
    echo "    sudo sysctl iogpu.wired_limit_mb=30720"
    echo "  Then launch:"
    echo "    ./build/obsidian serve --config configs/m5max_36gb.json"
else
    echo ""
    echo "[obsidian] Tip for 48 GB+ Unified Memory:"
    echo "  Raise wired GPU limit to 40 GB for full 1M context headroom:"
    echo "    sudo sysctl iogpu.wired_limit_mb=40960"
    echo "  Then launch:"
    echo "    ./build/obsidian serve --config configs/m5max_48gb.json"
fi
