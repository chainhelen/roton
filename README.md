<div align="center">

# roton

**Zero-friction Rust + Metal 4 / MPP inference engine for Apple Silicon.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M5)-black.svg)](#hardware-dispatch)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

</div>

---

`roton` is a pure-Rust LLM & MoE inference engine built from first principles for Apple Silicon (`M1`–`M5`). It compiles into a single dependency-free binary in seconds, requires **no Python** and **no Xcode** (Metal shaders compile at runtime), and automatically unlocks **Metal 4 / MetalPerformancePrimitives (`matmul2d`)** on macOS 26+ (Apple M5 GPU Neural Accelerators) while seamlessly falling back to **Metal 3 (`simdgroup_matrix`)** on M1–M4 and earlier macOS releases.

> Named after the *roton* quasiparticle in Landau's theory of superfluidity — zero-friction token flow across unified memory.

## Why `roton`?

| Goal | How `roton` approaches it |
|---|---|
| **Unlock Apple M5 without leaving M1–M4 behind** | Runtime capability dispatch: Metal 4 / MPP `matmul2d` (including native `int4b`/`uint4b` hardware tensor ops) on macOS 26+, Metal 3 `simdgroup_matrix` everywhere else. |
| **Zero-dependency single binary** | Pure Rust workspace (`roton-core`, `roton-metal`, `roton-cli`) with a tiny ARC Obj-C++ Metal shim. No Python runtime, no 15 GB Xcode download. |
| **Built for MoE & Coding Agents** | Native support planned for Qwen3.6, LFM2.5, and GLM-5.x MoE (KDA + DSA + MTP), plus online expert heat-profiling / personal domain pruning to fit giant MoEs into 24–48 GB Macs. |
| **Scale across Macs (v2.0)** | Heterogeneous multi-Mac clustering over Thunderbolt (`M5 + M4 + M3`) with weighted layer & expert partitioning. |

## Measured Kernel Performance (Apple M5 Pro · Apple10 · macOS 26)

Verified locally with `cargo run --release -- bench` (FP16 → FP32 GEMM, runtime-compiled MSL, checked against CPU FP32 reference):

| Workload / Kernel Path | Shape | GPU Time | Throughput / Bandwidth | Speedup | Parity |
|---|---|---:|---:|---:|---:|
| Prefill · Metal 3 (`simdgroup_matrix`, M1–M5 fallback) | 2048 × 2048 × 2048 | 4.08 ms | 4.21 TFLOPS | 1.00× | CPU ref |
| **Prefill · Metal 4 / MPP FP16 (`matmul2d`)** | 2048 × 2048 × 2048 | **1.06 ms** | **16.14 TFLOPS** | **3.84×** | `6.26e-7` |
| **Prefill · Metal 4 / MPP W8A16 (`half × int8`)** | 2048 × 2048 × 2048 | **1.07 ms** | **16.12 TFLOPS** | **3.83×** | `< 1e-2` |
| Decode · `Q8_0` GEMV (zero-copy unified memory) | 14336 × 4096 | 0.398 ms | **156.9 GB/s** | — | `< 1e-4` |
| **Decode · `Q4_0` GEMV (zero-copy unified memory)** | 14336 × 4096 | **0.138 ms** | **239.8 GB/s** | — | `< 1e-4` |

## Hardware Dispatch

```text
roton startup probe (MTLDevice + NSProcessInfo)
  ├── Apple10 (M5) + macOS 26+  ──▶ Metal 4 / MPP `matmul2d` (GPU Neural Accelerators)
  ├── Apple7–9 (M1–M4) + macOS 26+ ──▶ MPP `matmul2d` or Metal 3 `simdgroup_matrix` (auto-tuned)
  └── macOS 13–15 (any M-series) ──▶ Metal 3 `simdgroup_matrix` universal fallback
```

## Quick Start

Requires macOS on Apple Silicon, Rust (`rustup`), and Apple Command Line Tools (`xcode-select --install`).

```bash
git clone https://github.com/chainhelen/roton
cd roton

# 1. Inspect Apple Silicon GPU family, unified memory residency cap, and Metal 4 / MPP status
cargo run --release -- info

# 2. Check which MoE models fit all-in-memory vs hybrid streaming on your Mac
cargo run --release -- plan

# 3. Benchmark Metal 3 vs Metal 4 / MPP GEMM directly on your GPU
cargo run --release -- bench 2048 2048 2048

# 4. Inspect any GGUF v2/v3 model header, metadata, and tensor table
cargo run --release -- inspect /path/to/model.gguf
```

## Architecture & Roadmap

```text
crates/
├── roton-core/      # GGUF v2/v3 zero-copy loader, GGML quant layouts, memory/fit planner
├── roton-metal/     # Runtime MSL 3.1 & MSL 4.0/MPP bridge + Apple Silicon GPU kernels
└── roton-cli/       # Single-binary `roton` CLI (`info`, `plan`, `bench`, `inspect`)
```

Planned crates as milestones land:
- `roton-moe` — Top-K expert routing, hot-expert residency cache, online domain expert pruning
- `roton-server` — OpenAI (`/v1/chat/completions`) & Anthropic (`/v1/messages`) API + Coding Agent KV prefix parking
- `roton-cluster` — Heterogeneous multi-Mac Thunderbolt clustering (mDNS discovery + weighted sharding + TB5 RDMA)

Read the full technical design in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** and milestone plan in **[docs/ROADMAP.md](docs/ROADMAP.md)**.

## Contributing

Contributions, benchmarks on M1–M5 hardware, and kernel PRs are very welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT License](LICENSE-MIT) © 2026 [chainhelen](https://github.com/chainhelen).
