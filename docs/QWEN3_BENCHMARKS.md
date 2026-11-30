# Qwen3-1.7B prefill on the v0.5.0 release binary

Measured on November 30, 2026, on an Apple M5 Pro with 48 GiB unified memory and macOS 26.6.2. This compares **two paths inside roton**, not different inference engines.

| Raw prompt tokens | Metal 3 batch 64 | MPP batch 64 | Metal 3 / MPP |
|---:|---:|---:|---:|
| 5 | 252.11 ms | 214.43 ms | 1.18× |
| 117 | 464.44 ms | 323.77 ms | 1.43× |
| 453 | 1575.33 ms | 1059.28 ms | 1.49× |

Each value is the median of five fresh-process measurements after one discarded warmup for that prompt/backend. There are 30 measured runs and six discarded warmups. Runs were sequential, with Metal 3 measured before MPP for each prompt; backend order was not randomized. Model-side prefill includes weight staging and final logits, but excludes process startup, model loading and streaming output.

All 30 runs generated 16 tokens. The output hashes matched between Metal 3 and MPP within each prompt, with stable output across repeats. Sequential GEMV was not tested in this run; its comparison fields are `null` in the raw report. Short output agreement does not establish general correctness or quality parity.

[Raw measurements, output hashes, exact prompts and memory fields](benchmarks/v0.5.0-m5-pro-qwen3-1.7b-prefill.json).

## Reproduce

Download [v0.5.0](https://github.com/chainhelen/roton/releases/tag/v0.5.0), verify its `SHA256SUMS`, and download [Unsloth's Qwen3-1.7B Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/blob/main/Qwen3-1.7B-Q4_K_M.gguf). From a checkout of this repository:

```sh
python3 tools/bench-prefill.py Qwen3-1.7B-Q4_K_M.gguf \
  --binary /path/to/roton \
  --backends metal3 mpp --batch 64 --repeats 5 \
  --output qwen3-prefill.json
```

Python is used only by the measurement script; running roton itself requires no Python. Explicit `mpp` requires a supported GPU/OS; other Macs can run `--backends metal3` and report that result without a speedup ratio.

- Release source commit: `53083bb74523137413bdd685af0d02ae1c7d18ee`.
- Installed binary SHA256: `13520323acf9a44ce27fc4cabb46ef93cba87b656b67ab151a972a569f36c489`.
- GGUF SHA256: `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`.
- Batch size 64, context limit 1024, 16 generated tokens, greedy decoding, raw prompts with no chat template. The repeated synthetic prompts are in the raw JSON.

## Limits and earlier measurements

This is one model, quantization and machine. Desktop activity and clocks were not isolated or locked. Fresh processes can still benefit from operating-system file and shader caches. Peak process RSS is not total GPU/unified-memory residency. No decode-throughput, time-to-first-token or model-quality conclusion is established by this report.

The earlier README's Qwen3-1.7B 3.27× figure used a 22-token ChatML smoke prompt and different measurements. It is not the result of this repeated raw-prompt experiment. The README hero now uses the table above. The historical 3.84× figure is a separate 2048³ GEMM microbenchmark, not a model-level speedup.

The [archived llama.cpp comparison](REFERENCE_BENCHMARKS.md) used v0.3.0 and SmolLM2-135M. It is useful historical evidence, but does not establish Qwen3 performance against llama.cpp.
