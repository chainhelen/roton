# Contributing to `roton`

Thank you for your interest in contributing to `roton`!

## Try it without building

Start with the [release-binary quick start](README.md#quick-start). No model download is needed for `roton info` and `roton bench`. [First-run feedback](https://github.com/chainhelen/roton/issues/new?template=first-run.yml) can be a successful run, a failed installation, or a task that roton does not help with. A full benchmark suite is optional.

## Development Prerequisites

- Apple Silicon Mac (`M1`–`M5`) running macOS 13+ (macOS 26+ to test Metal 4 / MPP `matmul2d`)
- Rust toolchain (`rustup`, Edition 2024 / Rust 1.85+)
- Apple Command Line Tools (`xcode-select --install`; full Xcode is not required)

## Running Tests & Benchmarks

```bash
# Run all unit tests (including live Metal 3 & Metal 4 MPP parity checks)
cargo test

# Check formatting and lints
cargo fmt --all -- --check
cargo clippy --workspace --all-targets

# Run GEMM benchmark and share your Mac's numbers in PRs / Issues
cargo run --release -- info
cargo run --release -- bench 2048 2048 2048
cargo run --release -- bench 4096 4096 4096
```

## Kernel Correctness Policy

Every GPU kernel PR must include:
1. A unit test comparing GPU output against a reference CPU implementation (explicit tolerance documented).
2. Non-tile-aligned matrix dimensions in the test (e.g. `96 × 80 × 128`) to verify edge bounds checking.
3. Hardware info (`roton info`) and before/after benchmark numbers on at least one Apple Silicon Mac.
