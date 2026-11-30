# Model prefill benchmark: roton v0.3.0

For the newer same-model comparison with a pinned llama.cpp Metal build, including decode and whole-command latency, see [reference benchmarks](REFERENCE_BENCHMARKS.md). llama.cpp was faster on model-side prefill and decode in those tests.

This compares three paths in the same inference engine: sequential packed-weight GEMV, chunked Metal 3 FP16 GEMM, and chunked Metal 4 / MPP FP16 GEMM. It is not a comparison against llama.cpp or MLX.

## Setup

- Apple M5 Pro (Apple10), 48 GiB unified memory; macOS 26.6.2.
- Local release build of v0.3.0; binary SHA256 and measurement timestamp are in the raw JSON.
- Model: `SmolLM2-135M-Instruct-Q5_K_S.gguf`, SHA256 `604c0c03ddcc3539d54705d0a165bd7ea8e7e9f5acb4bc8456cf136ef09d9a4e`.
- Source: [bartowski/SmolLM2-135M-Instruct-GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF).
- Batch size 64, context capacity 1024, maximum generation 16 tokens, greedy decoding.
- One warmup run followed by five measured runs per prompt/backend. Every run starts a separate process. Backends were measured sequentially, not in parallel; no roton test jobs ran during this measurement. This is one developer machine, not a controlled hardware lab.
- Prompts are a short sentence and repeated versions of it. Exact text is in the JSON. This is a latency check, not a representative language-quality workload.

## Results

Median model-side prefill latency, including embedding preparation, scratch allocation, GPU weight staging, causal attention, command submission/wait and final logits. Excludes process startup, shader compilation, model loading, initial decode/KV-state allocation, decode steps and streaming. These are **not** total CLI time-to-first-token measurements.

| Prompt tokens | Sequential GEMV | Metal 3 batch 64 | MPP batch 64 | Sequential / MPP |
|---:|---:|---:|---:|---:|
| 5 | 25.22 ms | 30.17 ms | 20.74 ms | 1.22× |
| 117 | 501.49 ms | 53.43 ms | 32.77 ms | 15.30× |
| 453 | 4433.88 ms | 204.37 ms | 132.25 ms | 33.53× |

The five measured runs for each configuration produced the same 16-token text continuation as the sequential baseline. This is output-text agreement for these prompts, not bitwise logit parity or a quality assessment. FP16 conversion can change generated tokens elsewhere. Short prompts may not benefit from batching; the 5-token Metal 3 case was slower than sequential execution.

[Raw measurements, individual runs and output hashes](benchmarks/v0.3.0-m5-pro-smollm2-q5ks.json).

## Memory

| Prompt tokens | Path | Median process peak RSS (MiB) | Allocated prefill scratch (MiB) |
|---:|---|---:|---:|
| 5 | sequential | 31.70 | 0.00 |
| 5 | metal3 | 31.94 | 1.85 |
| 5 | mpp | 31.94 | 1.85 |
| 117 | sequential | 31.70 | 0.00 |
| 117 | metal3 | 32.16 | 3.80 |
| 117 | mpp | 32.06 | 3.80 |
| 453 | sequential | 31.67 | 0.00 |
| 453 | metal3 | 32.05 | 3.80 |
| 453 | mpp | 32.09 | 3.80 |

macOS `/usr/bin/time -l` process RSS does **not** account for all Metal buffers, GPU or unified-memory residency. In particular, the process RSS values above are smaller than the mapped model file and must not be read as total model memory use. Prefill scratch is reported separately from buffer sizes; it excludes the original model, KV cache and decode buffers.

For chunk capacity B, hidden size D, KV width KV and feed-forward width F, prefill allocates `4*B*(5*D + 2*KV + 3*F) + 2*B*max(D,F) + 2*D*max(D,F)` bytes. The final term is one reused FP16 projection buffer, independent of model layer count. The total scratch cap is 512 MiB; use sequential prefill if a model exceeds it. This is a first bounded-staging implementation, not native packed INT4 MPP or flash attention.

## Reproduce

The engine is available as a prebuilt binary. The optional benchmark script uses Python's standard library only.

```sh
python3 tools/bench-prefill.py SmolLM2-135M-Instruct-Q5_K_S.gguf \
  --binary ./roton --batch 64 --repeats 5 --output prefill-results.json
```

On a system without MPP, add `--backends sequential metal3`. Explicitly selecting MPP on an unsupported system returns an error rather than silently measuring a different path. For a single run:

```sh
./roton run SmolLM2-135M-Instruct-Q5_K_S.gguf "The capital of France is" \
  --max-tokens 16 --max-ctx 1024 --prefill-batch 64 --prefill-backend mpp
```

[Correctness checks and model validation](VALIDATION.md). Backend API reference: [Apple's Metal Performance Primitives programming guide](https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf).
