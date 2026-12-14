# Contributing to Obsidian

Thank you for your interest in contributing to Obsidian.

## Guidelines

1. Keep the engine dependency-free: pure C++20 on CPU/host and native Metal +
   Objective-C++ (`-fobjc-arc`) on Apple Silicon macOS.
2. Any new Metal kernel in `src/metal/kernels/` must have a matching CPU
   reference path in `src/cpu/` and a numerical unit test in `tests/`.
3. Verify builds pass both `test_kernels` and `macos-15` Metal shader
   compilation (`xcrun -sdk macosx metal` -> `obsidian.metallib`).
4. Keep commits focused, concise, and free of machine-local paths or secrets.
