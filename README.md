<div align="center">

# roton — Rust + Metal LLM inference for Apple Silicon

**Run GGUF models locally on your Mac with a single binary.**

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE-MIT)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(M1--M5)-black.svg)](#hardware-dispatch)
[![Rust](https://img.shields.io/badge/Rust-Edition%202024-orange.svg)](Cargo.toml)

<br><br>
<img src="docs/assets/m5-benchmark.svg" alt="roton Apple M5 Pro Metal 4 MPP vs Metal 3 Benchmarks" width="840">

</div>

---

`roton` is an experimental **Rust and Metal local LLM inference engine for Apple Silicon Macs**. It memory-maps GGUF weights into Metal buffers and ships as a prebuilt macOS arm64 binary, needing no Cargo, Rust, Python, Xcode, or dependencies beyond macOS system libraries.

v0.5.0 adds **`roton serve`: text-generation endpoints shaped like OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`, including SSE streaming**, and one-line **`install.sh`**. The server has no external Rust dependencies. It supports a limited text-only API subset; **tool calling and end-to-end Claude Code / OpenCode compatibility are not verified**. See the [HTTP quick start and supported scope](docs/HTTP_SERVER.md).

This builds on v0.4.0's **dense Qwen2 / Qwen2.5 and Qwen3 GGUF support** (NeoX RoPE, Q/K/V biases, explicit `head_dim` where `q_dim != hidden_size`, and per-head QK-Norm across both decode and chunked Metal 3 / MPP prefill), **temperature + top-p sampling** (`--temp`, `--top-p`, `--seed`), **ChatML / Llama-3 special-token formatting** (`--chat`), and an **interactive `roton chat` terminal REPL**.

Tested end-to-end on real GGUF checkpoints: **SmolLM2-135M-Instruct** (`Q8_0`, `Q4_K_M`, `Q5_K_M`, `Q5_K_S`), **Qwen2.5-0.5B-Instruct** (`Q4_K_M`), **Qwen3-0.6B** (`Q4_K_M`), and **Qwen3-1.7B** (`Q4_K_M`). Enable chunked prompt prefill with `--prefill-batch 64`; sequential prefill remains the default for `roton run` (`roton chat` defaults to batch 64).

The first stage focuses on a single Mac. **Version 2 is planned to connect multiple Macs over Thunderbolt**, combining their memory to run larger models. MoE expert profiling and pruning are research directions, not shipped capabilities.

> Named after the *roton* quasiparticle in Landau's theory of superfluidity.

> Timing note: current CLI decode throughput counts forward steps after prefill (including a stop-token prediction) and excludes streaming output time. The first output token is predicted during prefill.

## Measured Performance (Apple M5 Pro · Apple10 · macOS 26)

### Qwen2.5 & Qwen3 end-to-end smoke measurements (`v0.4.0`)

Apple M5 Pro (48 GiB, macOS 26), zero-copy `mmap` → Metal, `--chat` with ChatML special tokens, greedy decoding (`--temp 0`):

| Model (`Q4_K_M`) | Prompt | Prefill Path | Prefill | Decode | Notes |
|---|---:|---|---:|---:|---|
| **Qwen2.5-0.5B-Instruct** (`qwen2`, 24L, Q/K/V bias) | 18 tok | Sequential GEMV | 288.82 ms (62.3 tok/s) | 194.8 steps/s | Identical 26-tok reply across all 3 paths |
| **Qwen2.5-0.5B-Instruct** (`qwen2`) | 18 tok | Metal 3 batch 64 | 91.93 ms (195.8 tok/s) | 194.0 steps/s | 3.14× prefill vs sequential |
| **Qwen2.5-0.5B-Instruct** (`qwen2`) | 18 tok | **Metal 4 MPP batch 64** | **69.78 ms (258.0 tok/s)** | **199.1 steps/s** | **4.14× vs sequential, 1.32× vs Metal 3** |
| **Qwen3-0.6B** (`qwen3`, 28L, `q_dim=2048`, QK-Norm) | 21 tok | **Metal 4 MPP batch 64** | **78.71 ms (266.8 tok/s)** | **101.1 steps/s** | Native `<think>` output verified |

### Qwen3-1.7B repeated prefill measurements (`v0.5.0`)

Public release binary, Q4_K_M, raw prompts, batch 64, five measurements after one warmup per case/backend:

| Prompt tokens | Metal 3 | MPP | Metal 3 / MPP |
|---:|---:|---:|---:|
| 5 | 252.11 ms | 214.43 ms | 1.18× |
| 117 | 464.44 ms | 323.77 ms | 1.43× |
| 453 | 1575.33 ms | 1059.28 ms | 1.49× |

All 30 measured runs produced matching 16-token output within each prompt. These are model-side prefill timings, not startup latency or a comparison with other engines. [Raw data, reproducible commands and limits](docs/QWEN3_BENCHMARKS.md).

### Model prefill: sequential vs Metal 3 vs MPP (`v0.3.0`)

SmolLM2-135M-Instruct **Q5_K_S**, Apple M5 Pro, 48 GiB, macOS 26. Each cell is the median of 5 runs after one warmup, on the same model and prompt. Batch size: 64. This measures model-side prefill, including weight staging and final logits; process startup and model loading are excluded.

| Prompt tokens | Sequential GEMV | Metal 3 batch 64 | MPP batch 64 | Sequential / MPP |
|---:|---:|---:|---:|---:|
| 5 | 25.22 ms | 30.17 ms | 20.74 ms | 1.22× |
| 117 | 501.49 ms | 53.43 ms | 32.77 ms | 15.30× |
| 453 | 4433.88 ms | 204.37 ms | 132.25 ms | 33.53× |

All three paths produced the same 16-token continuation for these inputs. FP16 prefill can change outputs on other prompts. On the shortest input, Metal 3 batching was slower than sequential execution. These are comparisons **within roton**, not against llama.cpp or MLX.

[Raw results, memory figures and reproduction commands](docs/BENCHMARKS.md).

A [separate pinned llama.cpp Metal comparison](docs/REFERENCE_BENCHMARKS.md) now includes decode and whole-command latency on the same model and prompts. **llama.cpp was faster in model-side prefill and decode in every tested configuration.** The five configurations produced matching 32-token output text on these three inputs; this is not general model parity.

### Microbenchmarks (`roton bench`, runtime-compiled MSL vs CPU ref)

| Workload / Kernel Path | Shape | GPU Time | Throughput / Bandwidth | Speedup | Parity |
|---|---|---:|---:|---:|---:|
| Prefill · Metal 3 (`simdgroup_matrix`, M1–M5 fallback) | 2048 × 2048 × 2048 | 4.08 ms | 4.21 TFLOPS | 1.00× | CPU ref |
| **Prefill · Metal 4 / MPP FP16 (`matmul2d`)** | 2048 × 2048 × 2048 | **1.06 ms** | **16.14 TFLOPS** | **3.84×** | `6.26e-7` |
| **Prefill · Metal 4 / MPP W8A16 (`half × int8`)** | 2048 × 2048 × 2048 | **1.07 ms** | **16.12 TFLOPS** | **3.83×** | `< 1e-2` |
| **Decode · `Q4_0` GEMV (unified memory)** | 14336 × 4096 | **0.121 ms** | **273.6 GB/s** | — | `< 1e-4` |
| **Decode · `Q8_0` GEMV (`float4` vectorized)** | 14336 × 4096 | **0.246 ms** | **253.9 GB/s** | +62% | `< 1e-4` |
| **Decode · `Q4_K` GEMV (8-lane/superblock)** | 14336 × 4096 | **0.139 ms** | **237.4 GB/s** | +81% | `< 1e-4` |
| **Decode · `Q6_K` GEMV (8-lane/superblock)** | 14336 × 4096 | **0.209 ms** | **231.0 GB/s** | +43% | `< 1e-4` |

## Quick Start

Install the prebuilt Apple Silicon binary (the script verifies `SHA256SUMS`):

```sh
curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
roton info
```

Then download a model using the commands below. The installer does not download model weights.

### Manual installation

Download the Apple Silicon binary directly — **no Cargo, Rust, or Xcode required**. The build targets macOS 13+; CI checks macOS 15, and real-model inference has been tested on macOS 26.

```bash
(
set -eu
mkdir -p /tmp/roton-install "$HOME/.local/bin"
cd /tmp/roton-install
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.6.0/roton-macos-arm64.tar.gz
curl -fLO https://github.com/chainhelen/roton/releases/download/v0.6.0/SHA256SUMS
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

# Or chat interactively with Qwen3-0.6B / Qwen2.5-0.5B-Instruct:
curl -fL -o Qwen3-0.6B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf
roton chat Qwen3-0.6B-Q4_K_M.gguf --prefill-batch 64

# Or start the experimental text-generation HTTP server:
roton serve Qwen3-0.6B-Q4_K_M.gguf --port 8080 --prefill-batch 64

roton bench 2048 2048 2048
```

Use another terminal for the [curl request examples](docs/HTTP_SERVER.md). The server command stays in the foreground until stopped.

### Developers: build from source

Rust and Apple Command Line Tools are needed only when building from source.

```bash
git clone https://github.com/chainhelen/roton
cd roton
cargo build --release --locked
./target/release/roton info
```

## Current Support Scope & Limitations (`v0.6.0`)

- **Verified end-to-end today (`roton run`):**
  - Dense **`llama`**, **`qwen2` (Qwen2.5)**, and **`qwen3`** GGUF models (tied or untied `output.weight`, Q/K/V biases, explicit `head_dim` / `q_dim`, per-head QK-Norm), verified on **`SmolLM2-135M-Instruct`** (`Q8_0`/`Q4_K_M`/`Q5_K_M`/`Q5_K_S`), **`Qwen2.5-0.5B-Instruct-Q4_K_M`**, **`Qwen3-0.6B-Q4_K_M`**, and **`Qwen3-1.7B-Q4_K_M`** (plus `roton serve` OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` with SSE streaming).
  - Supported matrix tensor types: `Q8_0`, `Q4_0`, `Q4_K`, `Q5_0`, `Q5_1`, `Q5_K`, `Q6_K`, `F16`, `F32` (with `F32` RMSNorm weights).
  - Zero-copy `mmap` → Metal `newBufferWithBytesNoCopy`, built-in GGUF BPE / SentencePiece tokenizer, and single-command-buffer per-token GPU execution.
- **Current limitations:**
  - **HTTP support is text-only.** Tools, tool results and image blocks are not supported; unsupported fields may be silently ignored. Stop reasons are not yet accurate for token-limit termination. Endpoint shape alone does not establish coding-agent compatibility.
  - **Single-session KV prefix cache** in `roton serve` reuses the longest common prompt prefix across sequential turns (multi-slot concurrent `kv_park` is planned).
  - **Sequential prefill by default**; chunked FP16 prefill is opt-in and can change numerical rounding and generated tokens.
  - **MoE (`Qwen3.6` / `LFM2.5`), GLM-5.x** native runners, and tool-calling JSON grammar / persistent KV prefix caching across HTTP requests are planned milestones.

## Chunked prompt prefill

```sh
roton run SmolLM2-135M-Instruct-Q8_0.gguf "Your prompt here" \
  --max-tokens 32 --max-ctx 1024 --prefill-batch 64 --prefill-backend auto
```

Use `--prefill-batch 1` for the original sequential path, or 2–512 to process a chunk at a time. `--prefill-backend auto|metal3|mpp` chooses the FP16 matrix-multiply backend. The CLI reports the path used, elapsed prefill time and allocated scratch memory.

For each projection, the GPU unpacks GGUF weights into one reusable FP16 transpose buffer. Activations are cast to FP16 and matrix products accumulate into FP32 output. Weights stay mmap-backed; decode and the final LM head use packed GEMV. There is no full-model FP16 cache. Scratch is capped at 512 MiB; configurations above the cap return an error. Causal GQA and absolute-position RoPE handle chunk boundaries and preserve the KV cache for subsequent decode.

## Mixed-quant GGUF models

Support for Q5_0, Q5_1 and Q5_K decoding and Metal GEMV was added in v0.2.3. Mixed files can contain several tensor types: SmolLM2 Q4_K_M uses Q5_0 fallback tensors, while Q5_K_M and Q5_K_S use Q5_1 on dimensions that are not multiples of 256. These files now run; the old v0.2.1 binary rejected them.

```sh
curl -fL -o SmolLM2-135M-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf
roton run SmolLM2-135M-Instruct-Q4_K_M.gguf \
  "The capital of France is" --max-tokens 32 --max-ctx 256
```

See [validation and reproduction notes](docs/VALIDATION.md) for the tested files, upstream reference fixtures and numerical tolerances. Passing these checks does not establish full model parity or faster performance than other engines.

## Hardware Dispatch

Chunked prefill uses MPP FP16 when its pipeline compiles successfully, with Metal 3 fallback. For chunked prefill, pass `--prefill-backend metal3` or `mpp` to select a backend explicitly; unavailable MPP returns an error. Decode uses quantized GEMV. Automatic per-model tuning is not implemented.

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
└── roton-cli/       # Single-binary `roton` CLI (`info`, `plan`, `bench`, `inspect`, `run`, `chat`, `serve`)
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
