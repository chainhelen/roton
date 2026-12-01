# v0.6.0 first-run check

Checked on December 1, 2026 using the **public release binary**, installed into an isolated directory with `install.sh`. The release archive passed its published `SHA256SUMS`. Machine: Apple M5 Pro, 48 GiB unified memory, macOS 26.6.2; selected backend: Metal 4 / MPP.

This records the README's first-use path. It is a smoke check on one machine, not a repeated performance study or a comparison with another engine. [Full raw output, responses and hashes](benchmarks/v0.6.0-first-run.json).

## One-command demo

The README now offers `curl -fsSL https://raw.githubusercontent.com/chainhelen/roton/main/try.sh | sh`.
This script runs the existing **v0.6.0 release**, not a newly built engine. It pins
the release archive, executable and model SHA256 values, keeps verified files in
a cache directory, and writes a local `last-run.txt`. No telemetry is sent, shell
profiles are unchanged, and model generation works without PATH configuration.

Checked on December 1, 2026, on the same M5 Pro/macOS 26.6.2:

- **Empty cache:** downloaded the release and approximately 397 MB model from
  their public URLs, verified hashes, and generated the complete answer below.
- **Repeat run:** reused both verified files and generated the same answer.
- **`--gpu-only`, separate empty cache:** downloaded just the approximately
  360 KB release archive, ran GEMM/GEMV benchmarks, and created no model file.
- **Eight fixture-based checks:** download/corruption failures, cached reruns,
  paths with spaces and quotes, GPU-only mode, generation errors, invalid
  platforms/options and concurrent-run locking. These use tiny files and no
  network, and run on Linux and macOS in CI.

[Demo output, checksums and validation record](benchmarks/v0.6.0-demo.json).
The [README illustration](assets/first-answer.svg) reproduces the model output
from this run, including its empty thinking block; it omits diagnostic lines.
It is a rendered transcript, not a screenshot or a quality/performance claim.

The default cache is `~/Library/Caches/roton/demo/v0.6.0`. Override
`ROTON_DEMO_DIR` when invoking the script to choose another location. The report
contains the latest run only. Review it before copying it into a first-run issue;
the script does not submit feedback for you. Delete the cache directory to remove
the demo. `--help` lists the options. The existing `install.sh` remains available
for installing the executable into your usual shell PATH.

## GPU check without model weights

```sh
roton info
roton bench 2048 2048 2048
```

This invocation printed:

```text
[Prefill GEMM] (2048x2048 * 2048x2048) on Apple M5 Pro (Apple10)
  Metal 3 (simdgroup_matrix)      gpu=  4.36 ms    3.94 TFLOPS
  Metal 4 / MPP FP16 (matmul2d)   gpu=  1.06 ms   16.27 TFLOPS  (4.12x vs M3, diff=6.26e-7)
  Metal 4 / MPP W8A16 (int8)      gpu=  1.13 ms   15.21 TFLOPS  (3.86x vs M3)

[Decode GEMV Bandwidth] (14336x4096, single-token decode)
  Q8_0 GEMV (unified memory)      gpu= 0.274 ms   227.9 GB/s
  Q4_0 GEMV (unified memory)      gpu= 0.137 ms   241.2 GB/s
  Q4_K GEMV (8-lane/block)        gpu= 0.155 ms   213.3 GB/s
  Q6_K GEMV (8-lane/block)        gpu= 0.176 ms   274.7 GB/s
```

The CLI averages GPU timings internally: GEMM uses three warmups and ten timed iterations; GEMV uses five warmups and twenty timed iterations. Only one CLI invocation was collected here. GPU clocks and desktop activity were not controlled. Values will vary; these results do not measure model generation speed. The FP16 `diff` compares the two GPU paths on the generated input, not a complete-model accuracy check.

## First model answer

Use the [README download command](../README.md#2-generate-your-first-answer) for Qwen3-0.6B Q4_K_M. The pinned model is 396,705,472 bytes (about 397 MB).

```sh
roton run Qwen3-0.6B-Q4_K_M.gguf \
  "Reply with one sentence explaining what a GPU does. /no_think" \
  --chat --temp 0 --max-tokens 128 --max-ctx 512 --prefill-batch 64
```

Recorded stdout:

```text
<think>

</think>

A GPU is a powerful computing device that accelerates complex tasks by parallelizing the processing of data.
```

The log reported 22 prompt tokens, 24 generated tokens, MPP batch 64, and 19.68 MiB prefill scratch. This establishes that this command produces text with the released binary; it is not a model-quality evaluation.

## Chat and HTTP cache checks

The same model was used for these additional checks:

- `roton chat`, temperature 0, context 512, maximum 64 output tokens and batch 64: the inputs `Reply with OK only. /no_think` and `Reply with YES only. /no_think` produced `OK.` and `YES.` after empty thinking blocks. The second turn's log reported 18 cached prompt tokens.
- `roton serve`, bound to loopback, model ID `qwen3-local`, context 512 and batch 64: `/health` succeeded. OpenAI-shaped JSON was requested twice, followed by Anthropic-shaped JSON and SSE for both endpoints. All five requests completed; both SSE protocols emitted their terminal event.
- The repeated OpenAI request used the GPU prompt above, temperature 0 and maximum 128 output tokens. The two generated replies matched. Logs reported 0 cached prompt tokens for the first request and 21 for each subsequent request.

These observations check that prefix reuse is exercised. They do not establish a general cache speedup, concurrent-session isolation, SDK compatibility or correctness across arbitrary conversations. The server processes requests serially using one in-memory cache. See [supported HTTP scope](HTTP_SERVER.md).

## Provenance

- [v0.6.0 release](https://github.com/chainhelen/roton/releases/tag/v0.6.0), source commit `7016a57`.
- Binary SHA256: `ca946f29259a96f422090e534156e2870386b34f56affc6672e6665b869ab152`.
- [Model revision](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b).
- Model SHA256: `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.

The older [v0.5.0 Qwen3-1.7B repeated prefill report](QWEN3_BENCHMARKS.md) and [v0.3.0 llama.cpp comparison](REFERENCE_BENCHMARKS.md) remain separate experiments. Their results should not be relabeled as v0.6.0 measurements.
