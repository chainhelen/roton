# Experimental TCP layer pipeline

`roton cluster` partitions a dense GGUF model into contiguous layer ranges. Each
worker owns the weights and KV cache for its range. A coordinator tokenizes the
prompt, sends each token through the workers in order, and decodes the final
worker's greedy prediction. The existing Metal kernels perform the computation.

**Source-build preview; not included in the v0.6.0 release binary.** Verified on
one M5 Pro using two independent worker processes over loopback TCP. A physical
two-Mac Thunderbolt connection, larger-than-one-Mac models, mixed chips and RDMA
have not been tested. This establishes a correctness baseline, not a speedup claim.

## Build and run two workers

Build on an Apple Silicon Mac using the repository's Rust/Clang build setup:

```sh
cargo build --release
target/release/roton cluster --help
```

Use the Qwen3-0.6B Q4_K_M checkpoint linked in [FIRST_RUN.md](FIRST_RUN.md).
Its 28 layers can be split into `0:14` and `14:28`; the end is exclusive.
Every worker and the coordinator currently need an identical complete source
GGUF on disk. Paths may differ. SHA-256 must match across all processes.

Choose one random secret (for example, generate it with `openssl rand -hex 24`)
and set the **same** `ROTON_CLUSTER_TOKEN` in all three terminals. The examples
below use a placeholder that you must replace. Wait for `READY` from each worker.

Terminal A:

```sh
export ROTON_CLUSTER_TOKEN='REPLACE_WITH_YOUR_RANDOM_SECRET'
target/release/roton cluster worker Qwen3-0.6B-Q4_K_M.gguf \
  --layers 0:14 --listen 127.0.0.1:9101 --max-ctx 512
```

Terminal B:

```sh
export ROTON_CLUSTER_TOKEN='REPLACE_WITH_YOUR_RANDOM_SECRET'
target/release/roton cluster worker Qwen3-0.6B-Q4_K_M.gguf \
  --layers 14:28 --listen 127.0.0.1:9102 --max-ctx 512
```

Terminal C:

```sh
export ROTON_CLUSTER_TOKEN='REPLACE_WITH_YOUR_RANDOM_SECRET'
target/release/roton cluster verify Qwen3-0.6B-Q4_K_M.gguf \
  'The capital of France is' --chat --max-tokens 24 \
  --workers 127.0.0.1:9101,127.0.0.1:9102 --report cluster-check.json
```

`verify` runs the pipeline, then loads the full model locally and compares the
generated token IDs with the single-process sequential runner. It exits nonzero
on a mismatch. Use `run` instead of `verify` for generation without the full-model
reference allocation. Verification therefore needs a model that fits on one Mac.
Stop workers with Ctrl-C when finished.

For two Macs, first configure a private IP network between them. To use a
Thunderbolt Bridge, bind each worker to its actual bridge IP and put those IPs in
`--workers`, in layer order. roton uses ordinary TCP routing; it neither configures
macOS networking nor verifies that traffic traverses a Thunderbolt cable. Start
with this small checkpoint and `verify` before attempting larger models. Use only
a trusted private link: the protocol and shared token are **not encrypted**.

## What is partitioned

```text
coordinator: tokenizer, current token, one activation vector
    │ token ID + absolute position
    ▼
worker A: input embedding → layers 0..14 → FP32 hidden vector
    │ returned through coordinator, forwarded over persistent TCP
    ▼
worker B: layers 14..28 → output norm/head → greedy token ID
    │
    └── coordinator decodes text and starts the next position
```

- Each worker packs only its selected tensors into temporary local disk backing,
  mmaps that backing into Metal, and releases the original full-file mapping.
  The temporary pathname is unlinked after mapping; its disk space remains in use
  until the worker closes. Allow extra disk space for the selected weights.
- Only the first stage retains input embeddings. Only the last stage retains the
  output norm/head. With tied embeddings, the embedding tensor is duplicated at
  both ends. Total weight bytes can therefore exceed the original model size.
- KV cache allocations scale with **local** layer count. Logits/scratch,
  tokenizer metadata, the OS file cache and runtime overhead are additional.
  Reported `weights_bytes`/`kv_bytes` are allocation sizes, not peak process RAM.
- Startup hashes the whole checkpoint and copies selected weights. These costs
  are excluded from reported prefill/decode times. Activations travel through the
  coordinator; this prototype does not overlap different tokens or stages.

## Reproduce the local validation

The optional test harness uses Python 3's standard library. Worker and coordinator
commands themselves need no Python or external Rust crates.

```sh
python3 scripts/verify_cluster.py Qwen3-0.6B-Q4_K_M.gguf \
  --layers 28 --split 14 --output /tmp/roton-cluster-check
```

Choose a new output directory. The harness starts two loopback-only workers with
an ephemeral shared token, waits for readiness, saves raw logs and JSON, and stops
its own worker processes on completion or failure.

Recorded on 2026-12-01, M5 Pro 48 GiB / macOS 26.6.2, SHA-256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`:

| Check | Observed result |
| --- | --- |
| English / Chinese / Rust prompt, plus reconnect prompt | 88/88 generated token IDs exactly match the single-process path |
| Worker A, layers 0–13, context 512 | 258,106,368 weight bytes + 58,720,256 KV bytes |
| Worker B, layers 14–27, context 512 | 260,273,152 weight bytes + 58,720,256 KV bytes |
| Invalid ranges/order, duplicate address, wrong token, context overflow | Rejected |
| Invalid position/token, oversized frame, truncated connection | Rejected; next fresh session succeeds |
| Synthetic Llama/Qwen2/Qwen3 fixtures | Two- and three-stage logits match full execution, including fresh-session KV reuse |

[Raw local report](benchmarks/cluster-loopback-2026-12-01.json) contains token IDs,
timings, layer allocations and test names. Timings are single-run diagnostics;
they are not a repeated benchmark or a comparison with llama.cpp/MLX. The `ps`
snapshot is not a Metal/unified-memory peak measurement.

## Current limits and next gate

Greedy generation and sequential prefill only; dense `llama`, `qwen2`, `qwen3`
within the existing runner's compatibility. One active session per worker. All
workers must be available; disconnects abort the request and a new connection
starts from position zero. Fixed explicit ranges, bounded frames, exact checkpoint
identity, position checks and socket timeouts are implemented.

No cluster `serve` integration, batched prefill, tensor/expert parallelism,
automatic balancing, discovery, failover, TLS or RDMA. The next validation gate
is the **same checkpoint on two physical Macs**: record both chips/OS versions,
actual bridge route/link, repeated latency measurements and complete memory
accounting. Only then test a model that exceeds one machine's memory.
