# roton Roadmap

The product has two stages: a useful single-Mac inference engine, then combining
multiple Macs' memory over a private network such as Thunderbolt Bridge.

Current release: **v0.6.0**. Dense Llama/Qwen2/Qwen3 GGUF execution, chunked prefill,
chat, text HTTP/SSE serving and in-memory KV prefix reuse are implemented.

The source tree now has an **experimental TCP layer pipeline**: explicit layer
ranges, compact local weight mappings, local KV caches, checkpoint identity
checks and `cluster verify`. Qwen3-0.6B passed local two-process token parity;
synthetic fixtures cover two- and three-stage execution. See
[CLUSTER.md](CLUSTER.md) for commands and raw evidence. Two physical Macs,
Thunderbolt transport measurements and RDMA remain unverified. The next cluster
gate is physical two-Mac correctness and memory accounting, before performance
claims or automatic balancing.

Expert profiling/pruning remains a research direction, with quality evaluation required. It does not replace the second-stage Thunderbolt roadmap. Performance targets below are goals, not measured results.

---

## Milestone 0 — Bootstrap & M5 Hardware Bring-up (`v0.1.0` · Done)
- [x] Zero-dependency Rust Cargo workspace (`roton-core`, `roton-metal`, `roton-cli`)
- [x] Runtime-compiled Metal 3 (`simdgroup_matrix`) & Metal 4 / MPP (`matmul2d`) FP16 GEMM (zero Xcode)
- [x] Numerical parity unit test against CPU reference (`max_abs_err < 1e-2`)
- [x] Live M5 Pro benchmark (`15.95 TFLOPS` MPP vs `4.17 TFLOPS` Metal 3 — **3.83×**)
- [x] GGUF v2/v3 metadata & tensor parser + unified memory fit planner

## Milestone 1 — Dense Inference & Batched Prefill (`v0.2–0.3` · In Progress)
- [x] Zero-copy `mmap` GGUF weight loader → page-aligned `MTLBuffer` (`newBufferWithBytesNoCopy`)
- [x] Core Metal 3 + Metal 4 kernels: `Q4_0` / `Q8_0` / `Q4_K` / `Q6_K` / `F16` / `F32` decode GEMV (`239.8 GB/s` Q4_0 on M5 Pro), `RMSNorm`, `QK-Norm`, `add_bias`, `RoPE`, `Clamped SwiGLU`, GPU `kv_write`, online-softmax `GQA Decode Attention`, W8A16 MPP (`16.12 TFLOPS`)
- [x] Single-command-buffer per-token GPU execution (`batch_begin` / `batch_commit_wait`) + multi-layer GPU-vs-CPU parity test
- [x] Zero-dependency GGUF BPE / SentencePiece tokenizer + greedy decoding
- [x] Real end-to-end `SmolLM2-135M-Instruct-Q8_0.gguf` token generation via `roton run` (M5 Pro verified: `134.0 tok/s` prefill, `353.3 tok/s` decode)
- [x] Chunked FP16 model prefill through Metal 3 / MPP, causal GQA, absolute-position RoPE and bounded per-projection staging
- [ ] Native packed `int4b_format` MPP prefill without expanding a projection to FP16
- [ ] FP16 & Q8_0 KV Cache + split-K decode attention + flash-style prefill attention
- [x] `Q5_0` / `Q5_1` / `Q5_K` CPU decoders and fused Metal GEMV; pinned llama.cpp dequantization fixtures and GPU checks
- [x] Real SmolLM2-135M `Q4_K_M`, `Q5_K_M`, `Q5_K_S` GGUF inference
- [x] Qwen2.5/3 dense runner
- [ ] Broad tokenizer, logits and greedy token parity against pinned `llama.cpp` checkpoints
- [x] Temperature / top-p sampling
- **Exit criterion:** Batched prefill + verified greedy token parity vs `llama.cpp` across dense Llama & Qwen GGUF models, beating `llama.cpp` on M5 prefill.

## Milestone 2 — Fast MoE Engine (research; no assigned release)
- [ ] Batched top-K MoE router + fused SwiGLU expert dispatch (`roton-moe`)
- [ ] Full support for **LFM2.5-24B-A2B** and **Qwen3.6-35B-A3B** (including Gated DeltaNet layers)
- [ ] `MTLResidencySet` pinning (macOS 15+) + async command buffer pipelining
- **Exit criterion:** All-in-memory `Qwen3.6-35B-A3B` running smoothly on a 48 GB M5 Pro with full M1–M4 fallback verified.

## Milestone 3 — GLM-5.3-Flash + Online Expert Pruning (research; no assigned release)
- [ ] Native GLM-5.3-Flash kernels: KDA gated delta attention, absorbed DSA latent attention, clamped SwiGLU, mHC, MTP verify
- [ ] Three-tier expert residency (`GPU Pinned → RAM LRU → NVMe F_NOCACHE async prefetch`)
- [ ] `roton profile` + `roton prune` — personal domain expert pruning with quality perplexity report
- **Exit criterion:** Prune a 95–195 GB GLM-5.3-Flash checkpoint down to a 28 GB coding sub-model running >25 tok/s on 48 GB unified memory.

## Milestone 4 — Stable Single-Mac Engine (`v1.0.0`)
- [ ] Reproducible latency, throughput and peak-memory benchmarks against pinned llama.cpp / MLX versions on matching models and precision
- [ ] Bounded memory use, explicit model compatibility and regression coverage across supported Macs
- [ ] Embeddable inference API; serving adapters may follow without turning the engine into an agent harness
- **Exit criterion:** Public `v1.0.0` release with model correctness checks and reproducible M1–M5 benchmark charts.

## Milestone 5 — Heterogeneous Multi-Mac Thunderbolt Cluster (`v2.0.0`)
- [ ] `roton-cluster`: mDNS discovery over Thunderbolt bridge (`enX`)
- [ ] Weighted layer & MoE expert sharding across mixed Macs (`M5 + M4 + M3`)
- [x] Experimental persistent TCP pipeline with explicit layer ranges; local two-process verification
- [ ] Correctness, repeated latency and memory measurements on two physical Macs over Thunderbolt
- [ ] Separately implemented and validated Thunderbolt 5 RDMA backend
- **Exit criterion:** 3-Mac Thunderbolt cluster running GLM-5.2 4-bit seamlessly with automatic node weighting.
