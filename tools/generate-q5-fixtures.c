// Development-only fixture generator, linked against an external llama.cpp build.
// Run from crates/roton-core/tests/fixtures; see README.md there.
#include "ggml-quants.h"
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static uint32_t rng = 0x714b39a5;
static uint8_t next_byte(void) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return (uint8_t)rng;
}

static void save(const char *path, const void *data, size_t bytes) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite(data, 1, bytes, f) == bytes);
    assert(fclose(f) == 0);
}

int main(void) {
    // Fixture encoding is little-endian IEEE f32 / f16, as used by GGUF.
    const uint32_t endian = 1;
    assert(*(const uint8_t *)&endian == 1);
    const uint16_t scales[] = {0, 0x2000, 0xa400, 0x3000, 0x3400};
    block_q5_0 q0[15];
    block_q5_K qk[15];
    for (size_t i = 0; i < 15; ++i) {
        uint8_t *p = (uint8_t *)&q0[i];
        for (size_t j = 0; j < sizeof(q0[i]); ++j) p[j] = next_byte();
        p = (uint8_t *)&qk[i];
        for (size_t j = 0; j < sizeof(qk[i]); ++j) p[j] = next_byte();
        q0[i].d = scales[i % 5];
        qk[i].d = scales[i % 5];
        qk[i].dmin = scales[(i + 2) % 5] & 0x7fff;
        // Exercise high-bit extremes as well as random packed fields.
        if (i < 2) {
            memset(q0[i].qh, i ? 255 : 0, sizeof(q0[i].qh));
            memset(qk[i].qh, i ? 255 : 0, sizeof(qk[i].qh));
        }
    }
    float y0[15 * QK5_0], yk[15 * QK_K];
    dequantize_row_q5_0(q0, y0, 15 * QK5_0);
    dequantize_row_q5_K(qk, yk, 15 * QK_K);
    save("q5_0.bin", q0, sizeof(q0));
    save("q5_0.f32le", y0, sizeof(y0));
    save("q5_k.bin", qk, sizeof(qk));
    save("q5_k.f32le", yk, sizeof(yk));
    block_q5_1 q1[15];
    float y1[15 * QK5_1];
    for (size_t i = 0; i < 15; ++i) {
        q1[i].d = q0[i].d;
        q1[i].m = scales[(i + 3) % 5];
        memcpy(q1[i].qh, q0[i].qh, sizeof(q0[i].qh));
        memcpy(q1[i].qs, q0[i].qs, sizeof(q0[i].qs));
    }
    dequantize_row_q5_1(q1, y1, 15 * QK5_1);
    save("q5_1.bin", q1, sizeof(q1));
    save("q5_1.f32le", y1, sizeof(y1));
    return 0;
}
