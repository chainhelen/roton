<div align="center">

# roton — Rust + Metal LLM inference for Apple Silicon

**Run GGUF models locally on your Mac with a single binary.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M5)-black.svg)](#hardware-dispatch)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

</div>

---

`roton` is an experimental **Rust and Metal local LLM inference engine for Apple Silicon Macs**. It memory-maps GGUF weights into Metal buffers and ships as a prebuilt macOS arm64 binary, needing no Cargo, Rust, Python, Xcode, or dependencies beyond macOS system libraries.

Today, the runner supports dense llama-architecture models with greedy decoding and sequential prefill. SmolLM2-135M-Instruct has been tested in Q8_0, Q4_K_M, Q5_K_M and Q5_K_S. The next priority is connecting **batched Metal 4 / MPP prefill** to real model inference; current MPP numbers below are standalone kernel measurements.

The first stage focuses on a single Mac. **Version 2 is planned to connect multiple Macs over Thunderbolt**, combining their memory to run larger models. MoE expert profiling and pruning are research directions, not shipped capabilities.

> Named after the *roton* quasiparticle in Landau's theory of superfluidity — zero-friction token flow across unified memory.

> Timing note: current CLI decode throughput counts forward steps after prefill (including a stop-token prediction) and excludes streaming output time. The first output token is predicted during prefill. The historical v0.2.0 numbers below used the earlier timing convention and are not directly comparable.

## Measured Performance (Apple M5 Pro · Apple10 · macOS 26)

### End-to-End Inference (`roton run`, real GGUF checkpoint)

Measured locally on an Apple M5 Pro (48 GiB unified memory) with zero-copy `mmap` → Metal `newBufferWithBytesNoCopy` and single-command-buffer per-token execution:

```bash
./target/release/roton run SmolLM2-135M-Instruct-Q8_0.gguf \
  "The capital of France is" --max-tokens 64 --max-ctx 256
```

| Model | Quant | Prompt | Output Start | Prefill | Decode |
|---|---|---:|---|---:|---:|
| **SmolLM2-135M-Instruct** (`bartowski/SmolLM2-135M-Instruct-GGUF`) | `Q8_0` (138 MB) | 5 tok | `" Paris."` (64 tok) | **134.0 tok/s** | **353.3 tok/s** |

### Microbenchmarks (`roton bench`, runtime-compiled MSL vs CPU ref)

| Workload / Kernel Path | Shape | GPU Time | Throughput / Bandwidth | Speedup | Parity |
|---|---|---:|---:|---:|---:|
| Prefill · Metal 3 (`simdgroup_matrix`, M1–M5 fallback) | 2048 × 2048 × 2048 | 4.08 ms | 4.21 TFLOPS | 1.00× | CPU ref |
| **Prefill · Metal 4 / MPP FP16 (`matmul2d`)** | 2048 × 2048 × 2048 | **1.06 ms** | **16.14 TFLOPS** | **3.84×** | `6.26e-7` |
| **Prefill · Metal 4 / MPP W8A16 (`half × int8`)** | 2048 × 2048 × 2048 | **1.07 ms** | **16.12 TFLOPS** | **3.83×** | `< 1e-2` |
| Decode · `Q8_0` GEMV (zero-copy unified memory) | 14336 × 4096 | 0.398 ms | **156.9 GB/s** | — | `< 1e-4` |
| **Decode · `Q4_0` GEMV (zero-copy unified memory)** | 14336 × 4096 | **0.138 ms** | **239.8 GB/s** | — | `< 1e-4` |

## Quick Start

Download the Apple Silicon binary directly — **no Cargo, Rust, or Xcode required**. The build targets macOS 13+; CI checks macOS 15, and real-model inference has been tested on macOS 26.

```bash
(
set -eu
mkdir -p /tmp/roton-install "$HOME/.local/bin"
cd /tmp/roton-install
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.2.2/roton-macos-arm64.tar.gz
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.2.2/SHA256SUMS
shasum -a 256 -c SHA256SUMS
# Continue only if the checksum passes
tar -xzf roton-macos-arm64.tar.gz
install -m 755 roton "$HOME/.local/bin/roton"
)
export PATH="$HOME/.local/bin:$PATH"
roton info
```

Add the PATH line to `~/.zshrc` to use `roton` in new terminals. Releases are not yet Apple-notarized; if macOS blocks execution, review it through Privacy & Security rather than disabling system protections.

Download the example model and run it:

```bash
curl -fL -o SmolLM2-135M-Instruct-Q8_0.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
roton run SmolLM2-135M-Instruct-Q8_0.gguf \
  "The capital of France is" --max-tokens 64 --max-ctx 256
roton bench 2048 2048 2048
```

### Developers: build from source

Rust and Apple Command Line Tools are needed only when building from source.

```bash
git clone https://github.com/chainhelen/roton
cd roton
cargo build --release --locked
./target/release/roton info
```

## Current Support Scope & Limitations (`v0.2.2`)

- **Verified end-to-end today (`roton run`):**
  - Standard dense `llama` GGUF models with tied or untied `output.weight`, verified on **`SmolLM2-135M-Instruct-Q8_0.gguf`** (`bartowski/SmolLM2-135M-Instruct-GGUF`, 138 MB).
  - Supported matrix tensor types: `Q8_0`, `Q4_0`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `F16`, `F32` (with `F32` RMSNorm weights).
  - Zero-copy `mmap` → Metal `newBufferWithBytesNoCopy`, built-in GGUF BPE / SentencePiece tokenizer, and single-command-buffer per-token GPU execution.
- **Current limitations:**
  - **Greedy decoding only** (temperature / top-p sampling not yet wired into `roton run`).
  - **Sequential token-by-token prefill** (batched Metal 4 / MPP prompt prefill is next on the roadmap).
  - **Qwen, MoE (`Qwen3.6` / `LFM2.5`), and GLM-5.x** native runners and OpenAI/Anthropic HTTP serving are planned milestones (not yet implemented in `roton run`).

## Mixed-quant GGUF models

v0.2.2 adds Q5_0, Q5_1 and Q5_K decoding and Metal GEMV. Mixed files can contain several tensor types: SmolLM2 Q4_K_M uses Q5_0 fallback tensors, while Q5_K_M and Q5_K_S use Q5_1 on dimensions that are not multiples of 256. These files now run; the old v0.2.1 binary rejected them.

```sh
curl -fL -o SmolLM2-135M-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
roton run SmolLM2-135M-Instruct-Q4_K_M.gguf \
  "The capital of France is" --max-tokens 32 --max-ctx 256
```

See [validation and reproduction notes](docs/VALIDATION.md) for the tested files, upstream reference fixtures and numerical tolerances. Passing these checks does not establish full model parity or speed superiority over another engine.

## Hardware Dispatch

The following paths describe GEMM benchmarks. The model runner currently uses quantized GEMV and sequential prefill; automatic per-model tuning is not implemented.

```text
roton startup probe (MTLDevice + NSProcessInfo)
  ├── Apple10 (M5) + macOS 26+     ──▶ Metal 4 / MPP `matmul2d` (GPU Neural Accelerators)
  ├── Apple7–9 (M1–M4) + macOS 26+ ──▶ MPP `matmul2d` or Metal 3 `simdgroup_matrix` (capability-dependent)
  └── macOS 13–15 (any M-series)   ──▶ Metal 3 `simdgroup_matrix` universal fallback
```

## Architecture & Roadmap

```text
crates/
├── roton-core/      # GGUF v2/v3 zero-copy mmap loader, BPE/SentencePiece tokenizer, quant layouts, memory planner
├── roton-metal/     # Persistent Metal 3 & Metal 4/MPP engine, GPU kernels, GgufRunner
└── roton-cli/       # Single-binary `roton` CLI (`info`, `plan`, `bench`, `inspect`, `run`)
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
