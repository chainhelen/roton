# roton System Architecture

This document defines the long-term software architecture of **roton**, designed to evolve cleanly from a single-Mac Rust + Metal 4 / MPP inference engine (`v0.1`–`v1.0`) to an online MoE pruner and heterogeneous multi-Mac Thunderbolt cluster (`v2.0`).

## Implementation status

This is a design document, not a list of shipped capabilities. v0.3.0 runs dense llama-architecture GGUF models with greedy decoding. Sequential prefill is the default; opt-in chunked prefill uses Metal 3 or MPP FP16 GEMM, GPU staging of one projection at a time, absolute-position RoPE and causal GQA. Packed weights remain memory-mapped; quantized GEMV handles decode and the final LM head. Flash-style attention, native packed INT4 MPP and multi-Mac execution below remain designs, not shipped features.

The product sequence is **single-Mac inference first, Thunderbolt multi-Mac inference second**. Version 2 aims to combine Mac memory for models too large for a single machine, a similar use case to exo. Expert pruning is an additional research direction. MoE, pruning, residency sets, weight streaming and the automatic cluster design below remain planned. The CLI already provides chat and text HTTP/SSE serving. The source tree also has an [experimental explicit-range TCP layer pipeline](CLUSTER.md), verified with local worker processes; physical Thunderbolt and RDMA remain untested. The speed and memory targets below are not validated product claims.

---

## 1. Design Principles

1. **Zero-copy Unified Memory first:** On Apple Silicon, CPU and GPU share physical DRAM. Weights are memory-mapped (`mmap`) directly from GGUF/safetensors into page-aligned `MTLBuffer` (`newBufferWithBytesNoCopy`) with zero host-to-device staging copies.
2. **Hardware-aware runtime dispatch:** One binary runs on every Apple Silicon Mac (`M1`–`M5`). At startup, `roton-metal` probes GPU family (`Apple7`–`Apple10`) and OS version (`macOS 13`–`26+`) and binds the fastest verified kernel path.
3. **Zero Xcode / zero Python runtime:** Metal shaders are embedded via `include_str!` and compiled at runtime using `MTLDevice::newLibraryWithSource`, selecting `MTLLanguageVersion4_0` or `MTLLanguageVersion3_1` dynamically.
4. **Correctness before speed:** Every new Metal kernel (FP16, Q4_K, IQ2_XXS, int4b MPP, Flash Attention, KDA/DSA) must pass deterministic parity tests against a reference CPU implementation before merging.
5. **Minimal dependency surface:** Keep core crates lean so cold builds finish in seconds and debugging stays transparent.

---

## 2. Crate & Module Topology

```text
roton/
├── crates/
│   ├── roton-core/       [v0.1 ✓] Formats (GGUF v2/v3, safetensors), quant layouts,
│   │                              tokenizer, model configs, memory/fit planner
│   ├── roton-metal/      [v0.1 ✓] Objective-C++ ARC Metal shim + MSL 3.1 / 4.0 MPP
│   │                              compute shaders, buffer arena, residency sets
│   ├── roton-cli/        [v0.1 ✓] Single-binary entrypoint (`info`, `plan`, `bench`,
│   │                              `inspect`, `run`, future `serve`/`prune`)
│   ├── roton-moe/        [v0.5  ] Top-K routing, batched expert dispatch, hot-expert
│   │                              LRU cache, online domain profiler & weight pruner
│   ├── roton-server/     [v0.8  ] OpenAI + Anthropic HTTP server, Radix KV prefix cache,
│   │                              `kv_park` for coding agents, `ratatui` live TUI
│   └── roton-cluster/    [v2.0  ] mDNS discovery, heterogeneous weighted sharding,
│                                  Thunderbolt TCP / TB5 RDMA transport
```

### Dependency DAG

```text
roton-cli ──▶ roton-server ──▶ roton-moe ──▶ roton-metal ──▶ roton-core
          └──▶ roton-cluster ───────────────────────────────▶ roton-core
```

`roton-core` keeps Metal bindings out of its parsers, planners and tokenizers; its mmap implementation uses POSIX APIs. Core tests also run on Linux CI. The current cluster CLI links Metal and runs on macOS.

---

## 3. Compute Kernel Strategy (M5 Metal 4 / MPP vs M1–M4 Metal 3)

LLM inference has two distinct hardware bottlenecks on Apple Silicon:

| Phase | Bottleneck | M5 (Apple10, macOS 26+) Kernel | M1–M4 / macOS < 26 Fallback |
|---|---|---|---|
| **Prefill (`M >= 16`)** | Compute-bound (TFLOPS) | **Metal 4 / MPP `matmul2d`** (`half×half`, `half×int4b_format`, `bfloat×uint4b_format`) running on M5 GPU Neural Accelerators | **Metal 3 `simdgroup_matrix`** tiled FP16 GEMM + on-the-fly Q4_K / Q8_0 dequant into threadgroup memory |
| **Decode (`M = 1..4`)** | Memory-bandwidth-bound (GB/s) | **Bandwidth-optimal fused GEMV** (warp-reduced quantized dot products directly from shared unified memory) | Same quantized GEMV kernels (identical memory-bound physics across M1–M5) |
| **Attention** | Prefill: compute / Decode: KV bandwidth | Flash-style tiled prefill attention + split-K fused decode attention (FP16 & Q8_0 KV cache) | Same, using Metal 3 simdgroup primitives |

### Native 4-bit MPP Opportunity (`int4b_format`)
`MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h` on macOS 26+ supports hardware-accelerated mixed-precision multiplication directly between `half`/`bfloat` activations and `int4b_format`/`uint4b_format` weights. In `roton`, Phase 1.5 introduces a fast group-scaled INT4 (`int4-g64`) / repacked Q4_0 layout that feeds `matmul2d` directly without materializing full FP16 weight matrices in DRAM.

---

## 4. Unified Memory & Residency Management

Apple Silicon enforces a soft GPU residency cap (`recommendedMaxWorkingSetSize`, typically ~75–78% of physical RAM — e.g. `37.4 GiB` on a `48 GiB` MacBook Pro). Crossing that boundary triggers macOS memory compression and collapses throughput.

The planned runtime will enforce a memory budget through:
1. **Zero-copy weight mapping:** Align GGUF tensor slices to `4096` / `16384` bytes (`vm_page_size`) and wrap with `newBufferWithBytesNoCopy`.
2. **MTLResidencySet (macOS 15+):** Pin resident dense layers, KV buffers, and hot routed experts explicitly so the Metal driver avoids per-command-buffer residency tracking overhead.
3. **Three-tier MoE placement:**
   - **Tier 0 (Pinned GPU Resident):** Embeddings, Attention/DeltaNet projections, norms, shared experts, KV cache, and top-frequency routed experts.
   - **Tier 1 (Unified RAM LRU Arena):** Warm routed experts in page-aligned shared memory.
   - **Tier 2 (NVMe Direct Streaming):** Cold experts read asynchronously via `pread` + `F_NOCACHE` with next-layer prefetching when `model_size > usable_ram`.

---

## 5. Target Model Families & Native Layer Contracts

To avoid becoming a bloated generic wrapper while staying genuinely useful to everyday Mac users, `roton` focuses on two complementary tiers:

### Tier A — Everyday All-in-Memory Models (16–48 GB Macs, 40–150+ tok/s)
- **Qwen3.6-35B-A3B** (Hybrid Gated DeltaNet + Sparse/Full Attention + 256-expert MoE)
- **LFM2.5-24B-A2B** (Lightweight fast MoE ideal for local coding & CI tests)

### Tier B — Flagship MoE & GLM Architecture (GLM-5.3-Flash / GLM-5.2)
- **GLM-5.3-Flash (321B, 45 layers + MTP):**
  - **KDA (Kimi Delta Attention)** on 34/45 layers: `SiLU(ShortConv4(Wx))` + L2 norm (`eps` inside sqrt) + gated delta recurrence.
  - **DSA (DeepSeek/GLM Sparse Latent Attention)** on 11/45 layers with absorbed `kv_b_proj` (`33 KB/token` KV footprint instead of `1.39 MB/token`).
  - **Clamped SwiGLU** + **mHC hyper-connections**.
  - **MTP speculative draft head** verified in batches (`S <= 4`) on GPU.

### Signature Differentiator — Online Domain Expert Pruning (`roton prune`)
A 195 GB GLM-5.3-Flash model cannot fit into 48 GB RAM at full speed. However, individual workloads (e.g., Rust/Go systems coding) activate a highly skewed subset of routed experts:
1. User runs `roton profile` (or chats normally while `.roton_profile` records per-layer expert activation frequency & router gate mass).
2. `roton prune --target-gb 30` compacts only the active/high-mass experts per layer into a standalone personal GGUF/roton checkpoint, remapping router indices cleanly.
3. Research goal: a domain-specialized sub-model that fits in unified memory. Measure quality loss, perplexity and real workload throughput before making claims about acceleration.

---

## 6. Coding Agent Server & TUI (`roton-server`)

- **Protocols:** OpenAI `/v1/chat/completions` + Anthropic `/v1/messages` (native tool calling & thinking blocks for Claude Code / OpenCode / Cursor).
- **Prefix Radix Tree + `kv_park`:** Coding agents frequently interleave short utility calls ("summarize title", "classify intent") mid-session. `roton-server` parks the long coding conversation KV slot instead of evicting it, eliminating repeated 32K-token prefills.
- **Live Terminal Dashboard (`ratatui`):** Real-time tok/s sparkline, Metal residency bar, active expert heatmap per layer, and KV prefix hit ratio.

---

## 7. Heterogeneous Multi-Mac Thunderbolt Cluster (`roton-cluster`, v2.0)

Designed so mixed fleets (e.g. `M5 Pro 48 GB + M4 Pro 48 GB + M3 Max 64 GB`) combine memory and compute without choking on the slowest node:

1. **Zero-config discovery:** Nodes announce `(chip_family, free_metal_gb, measured_gemm_tflops, measured_bw_gbs)` over mDNS on the Thunderbolt bridge (`bridge0` / `enX`).
2. **Weighted partitioning:**
   - For **Pipeline / Layer Parallelism**: assign layer counts proportionally to each Mac's usable Metal memory and compute weight.
   - For **MoE Expert Parallelism**: assign routed experts per layer by weighted consistent hashing so each node computes its local experts in parallel and returns only compact hidden states (`dim × sizeof(fp16)` per active token).
3. **Transport abstraction:** Trait `ClusterTransport` supporting low-latency persistent TCP first, with an opt-in **Thunderbolt 5 RDMA** backend on macOS 26.2+.
