#!/usr/bin/env bash
# Double-click on macOS to build (if needed) and start the Obsidian Metal API server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -x "./build/obsidian" ]; then
    bash ./tools/mac_bringup.sh
fi

MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB="$((MEM_BYTES / 1073741824))"
CFG="configs/m5max_48gb.json"
if [ "$MEM_GB" -le 40 ]; then
    CFG="configs/m5max_36gb.json"
fi

echo "[obsidian] Starting server with $CFG..."
exec ./build/obsidian serve --config "$CFG"
