# roton v0.3.0 and llama.cpp Metal: measured CLI inference

Measured November 30, 2026 on one Apple M5 Pro with 48 GiB unified memory and macOS 26.6.2. **llama.cpp was faster in model-side prefill and decode in every configuration below.** roton completed the shortest whole CLI invocation sooner, but was slower on the medium and long prompts. This is a small-model diagnostic, not a general engine ranking.

## What was held constant

- The same `SmolLM2-135M-Instruct-Q5_K_S.gguf`, SHA256 `604c0c03ddcc3539d54705d0a165bd7ea8e7e9f5acb4bc8456cf136ef09d9a4e`.
- The same raw prompts: 5, 117 and 453 tokens in both engines. No chat template. The longer prompts repeat a sentence, so this is not a representative language-quality workload.
- Context capacity 1024, greedy generation, maximum 32 output tokens, no repetition/frequency/presence penalty, no prompt cache.
- All timed runs performed 31 post-prefill decode steps; the first generated token is predicted during prefill. All produced identical 32-token output text after removing only the CLI-added trailing newlines. This does not establish matching logits or general model quality.
- One fresh process per run, one discarded warmup per prompt/configuration, then five measured runs. Configurations rotate order each round; no benchmark runs execute in parallel. Median values are shown. Ordinary desktop activity was not isolated, clocks were not locked and caches were not flushed.

roton source: [`db0ae722`](https://github.com/chainhelen/roton/tree/db0ae722ce35850bbed3af6c32e70133580e5564). llama.cpp source: [`9a278b02`](https://github.com/ggml-org/llama.cpp/tree/9a278b02b83d476d7c9758c8c91e32392f896e66), an unmodified local Release build of `llama-completion`, version 1.1.0-dev. Metal was enabled, all 31/31 model layers were offloaded to the Apple M5 Pro, and CPU thread counts were fixed at six. Both builds use runtime Metal shader compilation. Binary/library hashes and backend verification are in the raw results.

## Configurations and timing boundaries

roton uses FP32 KV caches. Its sequential path is the default; Metal 3 and MPP prefill use batches of 64 and FP16 matrix operands, retaining packed-weight decode. llama.cpp has two configurations: batch/ubatch 64 with FP32 KV and flash attention off to align those settings, plus batch/ubatch 512 with FP16 KV and flash attention auto to avoid judging the reference only on constrained settings. These settings do not make the implementations numerically identical.

llama.cpp's default internal warmup remains enabled in every process. roton does not provide an equivalent internal warmup switch. Thus the native timers describe these CLI execution paths, **not identically warmed compute kernels**. Both also receive the separate discarded process-level warmup described above.

- **Native prefill**: each engine's reported model-side prompt timing. roton includes scratch allocation/staging, command submission/wait and final logits; llama.cpp reports its prompt evaluation timer. Startup, loading and llama.cpp's internal warmup are outside these timers. They are not end-to-end time to first token.
- **Decode steps/s**: each engine's reported post-prefill forward-step rate. These exclude the first output token; the scripts do not divide all 32 output tokens by decode time.
- **Whole command**: external elapsed time around process execution, including initialization, loading, internal warmup where present, generation, output and teardown. This is not an already-loaded server benchmark or TTFT measurement.

## Results

| Prompt tokens | Configuration | Native prefill (ms) | Decode (steps/s) | Whole command (ms) |
|---:|---|---:|---:|---:|
| 5 | roton sequential | 26.21 | 365.1 | 153.39 |
| 5 | roton Metal 3 / 64 | 27.91 | 373.1 | 152.31 |
| 5 | roton MPP / 64 | 20.61 | 368.4 | 145.68 |
| 5 | llama.cpp Metal / 64 / FP32 KV | 5.15 | 454.5 | 211.79 |
| 5 | llama.cpp Metal / 512 / FP16 KV | 3.20 | 502.5 | 201.45 |
| 117 | roton sequential | 467.21 | 151.8 | 713.84 |
| 117 | roton Metal 3 / 64 | 50.09 | 152.0 | 297.07 |
| 117 | roton MPP / 64 | 31.64 | 151.5 | 277.04 |
| 117 | llama.cpp Metal / 64 / FP32 KV | 20.12 | 487.2 | 224.87 |
| 117 | llama.cpp Metal / 512 / FP16 KV | 11.30 | 528.4 | 208.85 |
| 453 | roton sequential | 4395.50 | 54.9 | 5001.43 |
| 453 | roton Metal 3 / 64 | 204.45 | 55.0 | 810.24 |
| 453 | roton MPP / 64 | 131.85 | 55.0 | 738.99 |
| 453 | llama.cpp Metal / 64 / FP32 KV | 52.87 | 460.1 | 263.07 |
| 453 | llama.cpp Metal / 512 / FP16 KV | 15.34 | 534.0 | 215.57 |

The larger llama.cpp configuration also changes KV precision and attention selection. Compare it as a separate deployment configuration, not a batch-size-only experiment. No tuning sweep was performed for either engine.

macOS process peak RSS is retained in the raw JSON, but it does not account for all Metal/GPU/unified-memory residency. The very small roton RSS must not be interpreted as total model memory or as a memory advantage over llama.cpp.

## Reproduce

Build the fixed llama.cpp revision outside the roton checkout:

```sh
git clone https://github.com/ggml-org/llama.cpp llama-reference
git -C llama-reference checkout 9a278b02b83d476d7c9758c8c91e32392f896e66
cmake -S llama-reference -B llama-reference/build-metal \
  -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build llama-reference/build-metal --target llama-completion -j 6
```

Use roton built from the source revision above and the model linked in the [validation notes](VALIDATION.md). From the roton checkout:

```sh
cargo build --release --locked
python3 tools/bench-reference.py /path/to/SmolLM2-135M-Instruct-Q5_K_S.gguf \
  --roton target/release/roton \
  --llama /path/to/llama-reference/build-metal/bin/llama-completion \
  --llama-source /path/to/llama-reference \
  --repeats 5 --max-tokens 32 --threads 6 --output comparison.json
```

The script requires macOS and an available MPP backend for this five-configuration matrix. It performs no downloads, verifies full Metal offload during discarded llama.cpp warmups, checks prompt counts, and records every output hash and individual measurement. It uses Python's standard library and `/usr/bin/time -l`. Only filenames, hashes and public hardware/build information are written to the report, not local absolute paths or usernames.

[Raw measurements](benchmarks/v0.3.0-m5-pro-llama-comparison.json) · [Benchmark script](../tools/bench-reference.py) · [Earlier roton-only prefill benchmark](BENCHMARKS.md)

## What to investigate next

The largest observed gap is long-context decode: roton falls from roughly 368 steps/s on the short prompt to 55 on the long prompt, while the reference stays above 460 in both configurations. Profile attention/KV reads and command execution to locate that cost before selecting an optimization; these measurements alone do not identify the bottleneck. Prefill also needs work before making a competitive speed claim.

Next correctness coverage should include diverse prompts, larger models, token IDs and logits. These three repeated-sentence cases establish only this output-text check. The earlier ad hoc CPU reference experiment is not the reference used for these measurements.
