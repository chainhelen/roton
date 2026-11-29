# roton Roadmap

Each milestone has a concrete, measurable exit criterion before moving to the next phase.

---

## Milestone 0 — Bootstrap & M5 Hardware Bring-up (`v0.1.0` · Done)
- [x] Zero-dependency Rust Cargo workspace (`roton-core`, `roton-metal`, `roton-cli`)
- [x] Runtime-compiled Metal 3 (`simdgroup_matrix`) & Metal 4 / MPP (`matmul2d`) FP16 GEMM (zero Xcode)
- [x] Numerical parity unit test against CPU reference (`max_abs_err < 1e-2`)
- [x] Live M5 Pro benchmark (`15.95 TFLOPS` MPP vs `4.17 TFLOPS` Metal 3 — **3.83×**)
- [x] GGUF v2/v3 metadata & tensor parser + unified memory fit planner

## Milestone 1 — First Real Tokens End-to-End (`v0.2.0` · Weeks 1–2)
- [x] Zero-copy `mmap` GGUF weight loader → page-aligned `MTLBuffer` (`newBufferWithBytesNoCopy`)
- [x] Core Metal 3 + Metal 4 kernels: `Q4_0` / `Q8_0` decode GEMV (`239.8 GB/s` on M5 Pro), `RMSNorm`, `RoPE`, `Clamped SwiGLU`, online-softmax `GQA Decode Attention`, W8A16 MPP (`16.12 TFLOPS`)
- [ ] `Q4_K` / `Q6_K` decode GEMV & native `int4b_format` MPP `matmul2d` prefill
- [x] End-to-end multi-layer quantized GPU Transformer decode pipeline with 4-token autoregressive CPU parity test
- [ ] FP16 & Q8_0 KV Cache + split-K decode attention + flash-style prefill attention
- [ ] BPE tokenizer (loaded directly from GGUF metadata) + greedy/top-p sampler
- **Exit criterion:** Greedy token-for-token parity vs `llama.cpp` on a small dense GGUF (Qwen2.5/3 1.5B–7B) + `roton bench` beats `llama.cpp` on M5 prefill.

## Milestone 2 — Fast MoE Engine (`v0.5.0` · Weeks 3–5)
- [ ] Batched top-K MoE router + fused SwiGLU expert dispatch (`roton-moe`)
- [ ] Full support for **LFM2.5-24B-A2B** and **Qwen3.6-35B-A3B** (including Gated DeltaNet layers)
- [ ] `MTLResidencySet` pinning (macOS 15+) + async command buffer pipelining
- **Exit criterion:** All-in-memory `Qwen3.6-35B-A3B` running smoothly on a 48 GB M5 Pro with full M1–M4 fallback verified.

## Milestone 3 — GLM-5.3-Flash + Online Expert Pruning (`v0.8.0` · Weeks 6–9)
- [ ] Native GLM-5.3-Flash kernels: KDA gated delta attention, absorbed DSA latent attention, clamped SwiGLU, mHC, MTP verify
- [ ] Three-tier expert residency (`GPU Pinned → RAM LRU → NVMe F_NOCACHE async prefetch`)
- [ ] `roton profile` + `roton prune` — personal domain expert pruning with quality perplexity report
- **Exit criterion:** Prune a 95–195 GB GLM-5.3-Flash checkpoint down to a 28 GB coding sub-model running >25 tok/s on 48 GB unified memory.

## Milestone 4 — Coding Agent Server & TUI (`v1.0.0` · Weeks 10–12)
- [ ] OpenAI (`/v1/chat/completions`) & Anthropic (`/v1/messages`) compatible server (`roton-server`)
- [ ] Radix KV prefix cache + `kv_park` for zero-recompute Claude Code / OpenCode workflows
- [ ] `ratatui` live terminal monitor (tok/s, active expert heatmap, Metal residency, KV hit rate)
- **Exit criterion:** Public `v1.0.0` release + Show HN / r/LocalLLaMA / r/rust launch with reproducible M1–M5 benchmark charts.

## Milestone 5 — Heterogeneous Multi-Mac Thunderbolt Cluster (`v2.0.0`)
- [ ] `roton-cluster`: mDNS discovery over Thunderbolt bridge (`enX`)
- [ ] Weighted layer & MoE expert sharding across mixed Macs (`M5 + M4 + M3`)
- [ ] Persistent low-latency TCP transport + optional macOS 26.2+ Thunderbolt 5 RDMA backend
- **Exit criterion:** 3-Mac Thunderbolt cluster running GLM-5.2 4-bit seamlessly with automatic node weighting.
