# Q5 reference fixtures

These files contain 15 packed blocks per format (`Q5_0`, `Q5_1`, `Q5_K`) and their decoded IEEE-754 float32 values in little-endian order. Expected values come from **llama.cpp**, not roton's decoder.

Reference: [ggml-org/llama.cpp at 9a278b02b83d476d7c9758c8c91e32392f896e66](https://github.com/ggml-org/llama.cpp/tree/9a278b02b83d476d7c9758c8c91e32392f896e66), `ggml/src/ggml-quants.c` functions `dequantize_row_q5_0`, `dequantize_row_q5_1`, `dequantize_row_q5_K`. llama.cpp is MIT licensed.

The input generator is `tools/generate-q5-fixtures.c`. It uses deterministic packed bytes, finite positive/negative/zero scales, nonzero minima, random scale packing and high-bit masks. It calls the compiled upstream reference functions to produce the expected outputs. No llama.cpp dependency is added to roton or its CI; the checked-in fixtures are enough for normal tests.

To regenerate on an Apple Silicon development machine (from the roton repository root):

```sh
git clone https://github.com/ggml-org/llama.cpp /tmp/roton-llama-reference
git -C /tmp/roton-llama-reference checkout 9a278b02b83d476d7c9758c8c91e32392f896e66
cmake -S /tmp/roton-llama-reference -B /tmp/roton-llama-reference/build \
  -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build /tmp/roton-llama-reference/build --target ggml-base -j 4
clang -std=c11 \
  -I /tmp/roton-llama-reference/ggml/include \
  -I /tmp/roton-llama-reference/ggml/src \
  tools/generate-q5-fixtures.c \
  -L /tmp/roton-llama-reference/build/bin -lggml-base \
  -Wl,-rpath,/tmp/roton-llama-reference/build/bin -o /tmp/roton-generate-q5
(cd crates/roton-core/tests/fixtures && /tmp/roton-generate-q5 && shasum -a 256 -c SHA256SUMS)
```

CPU row decoding must match every reference float exactly. Metal GEMV is compared to an f64 dot product over the same external values with tolerance `1e-4 + 1e-5 * abs(reference)` per output. Shapes cover 1/3/5/7 rows, 1/2/3/33 blocks per row, nonzero weight offsets, output-tail sentinels, and immediate and batched dispatch. The tests do not establish full tokenizer or model-logit parity with llama.cpp.
