#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]
// Dispatch: grid=(n_rows, 1, 1), threadgroup=(min(256, next_pow2), 1, 1)
// ---------------------------------------------------------------------------
struct RmsNormParams {
    uint dim;
    float eps;
};

kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device const float* xr = x + row * p.dim;
    device float* yr = out + row * p.dim;

    float local_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        float v = xr[i];
        local_sq += v * v;
    }

    float sg_sum = simd_sum(local_sq);
    threadgroup float partial[8];
    if (lane == 0) {
        partial[sgitg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    uint n_sg = (tpg + 31) / 32;
    if (tid == 0) {
        for (uint s = 0; s < n_sg; ++s) {
            total_sq += partial[s];
        }
        partial[0] = rsqrt(total_sq / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial[0];
    for (uint i = tid; i < p.dim; i += tpg) {
        yr[i] = xr[i] * inv_rms * w[i];
    }
}

// ---------------------------------------------------------------------------
// 2. RoPE (in-place on [n_heads, head_dim] for a single token at position `pos`)
// Dispatch: grid=(n_heads, 1, 1), threadgroup=(head_dim / 2, 1, 1)
// ---------------------------------------------------------------------------
struct RopeParams {
    uint head_dim;
    uint pos;
    float theta;
    uint n_heads;
    uint neox; // 0 = interleaved (2i, 2i+1), 1 = NeoX half-split (i, i + head_dim/2)
};

kernel void rope_f32(
    device float* x [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint pair_idx [[thread_index_in_threadgroup]]
) {
    uint half_dim = p.head_dim / 2;
    if (pair_idx >= half_dim) return;

    float freq = pow(p.theta, -2.0f * float(pair_idx) / float(p.head_dim));
    float angle = float(p.pos + group.y) * freq;
    float c = cos(angle);
    float s = sin(angle);

    device float* h = x + (group.y * p.n_heads + group.x) * p.head_dim;
    uint i0 = p.neox ? pair_idx : (pair_idx * 2);
    uint i1 = p.neox ? (pair_idx + half_dim) : (pair_idx * 2 + 1);

    float v0 = h[i0];
    float v1 = h[i1];
    h[i0] = v0 * c - v1 * s;
    h[i1] = v0 * s + v1 * c;
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU (supports optional GLM-5.3-Flash clamped SwiGLU when limit > 0)
// out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------
struct SwiGluParams {
    uint n;
    float clamp_limit; // <= 0 disables clamping
};

kernel void swiglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant SwiGluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float g = gate[gid];
    float u = up[gid];
    if (p.clamp_limit > 0.0f) {
        g = min(g, p.clamp_limit);
        u = clamp(u, -p.clamp_limit, p.clamp_limit);
    }
    float silu_g = g / (1.0f + exp(-g));
    out[gid] = silu_g * u;
}

// ---------------------------------------------------------------------------
// 4. Residual add: dst[i] += src[i]
// ---------------------------------------------------------------------------
kernel void add_residual_f32(
    device float* dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        dst[gid] += src[gid];
    }
}

// ---------------------------------------------------------------------------
// 5. High-bandwidth Q8_0 decode GEMV: y[out_dim] = W_q8[out_dim, in_dim] * x[in_dim]
// 1 simdgroup (32 lanes) per output row; 4 simdgroups (4 rows) per threadgroup.
// GGML Q8_0 block: 2-byte f16 scale + 32 int8 weights = 34 bytes / 32 elements.
// ---------------------------------------------------------------------------
struct GemvParams {
    uint out_dim;
    uint in_dim;
};

struct Q8_0Block {
    half d;
    int8_t qs[32];
};

kernel void q8_0_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;

    uint n_blocks = p.in_dim / 32;
    uint row_bytes = n_blocks * 34;
    device const uchar* row_ptr = w_bytes + (ulong)row * (ulong)row_bytes;

    float acc = 0.0f;
    for (uint b = lane; b < n_blocks; b += 32) {
        device const uchar* bp = row_ptr + (ulong)b * 34;
        float d = float(*reinterpret_cast<device const half*>(bp));
        device const int8_t* qs = reinterpret_cast<device const int8_t*>(bp + 2);
        device const float4* xb4 = reinterpret_cast<device const float4*>(x + b * 32);

        float sum = 0.0f;
        for (uint i = 0; i < 8; ++i) {
            float4 xv = xb4[i];
            float4 qv = float4(qs[i * 4], qs[i * 4 + 1], qs[i * 4 + 2], qs[i * 4 + 3]);
            sum += dot(qv, xv);
        }
        acc += d * sum;
    }

    float total = simd_sum(acc);
    if (lane == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// 6. High-bandwidth Q4_0 decode GEMV: y[out_dim] = W_q4[out_dim, in_dim] * x[in_dim]
// 1 simdgroup (32 lanes) per output row; 4 simdgroups (4 rows) per threadgroup.
// GGML Q4_0 block: 2-byte f16 scale + 16 packed bytes = 18 bytes / 32 elements.
// ---------------------------------------------------------------------------
kernel void q4_0_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;

    uint n_blocks = p.in_dim / 32;
    uint row_bytes = n_blocks * 18;
    device const uchar* row_ptr = w_bytes + (ulong)row * (ulong)row_bytes;

    float acc = 0.0f;
    for (uint b = lane; b < n_blocks; b += 32) {
        device const uchar* bp = row_ptr + b * 18;
        half d_h = *reinterpret_cast<device const half*>(bp);
        float d = float(d_h);
        device const uchar* qs = bp + 2;
        device const float* xb = x + b * 32;

        float sum = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            uchar byte_v = qs[j];
            float q0 = float(int(byte_v & 0x0Fu) - 8);
            float q1 = float(int((byte_v >> 4) & 0x0Fu) - 8);
            sum += q0 * xb[j] + q1 * xb[j + 16];
        }
        acc += d * sum;
    }

    float total = simd_sum(acc);
    if (lane == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// 7. Online-softmax GQA Decode Attention (single query token, seq_len keys)
// q: [n_heads, head_dim]
// k_cache, v_cache: [max_seq, n_kv_heads, head_dim]
// out: [n_heads, head_dim]
// Dispatch: grid=(n_heads, 1, 1), threadgroup=(32, 1, 1) (1 simdgroup per head)
// ---------------------------------------------------------------------------
struct AttnDecodeParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint seq_len;
    float scale;
};

kernel void gqa_attention_decode_f32(
    device const float* q [[buffer(0)]],
    device const float* k_cache [[buffer(1)]],
    device const float* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant AttnDecodeParams& p [[buffer(4)]],
    uint2 query [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint head = query.x;
    if (head >= p.n_heads) return;
    uint group = p.n_heads / p.n_kv_heads;
    uint kv_head = head / group;
    uint kv_stride = p.n_kv_heads * p.head_dim;

    device const float* qh = q + (query.y * p.n_heads + head) * p.head_dim;
    device float* oh = out + (query.y * p.n_heads + head) * p.head_dim;

    // Supports head_dim up to 256 (8 floats per lane across 32 lanes)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_running = -INFINITY;
    float l_running = 0.0f;

    for (uint t = 0; t < p.seq_len + query.y; ++t) {
        device const float* kh = k_cache + t * kv_stride + kv_head * p.head_dim;
        device const float* vh = v_cache + t * kv_stride + kv_head * p.head_dim;

        float dot = 0.0f;
        for (uint d = lane; d < p.head_dim; d += 32) {
            dot += qh[d] * kh[d];
        }
        float score = simd_sum(dot) * p.scale;

        float m_new = max(m_running, score);
        float alpha = exp(m_running - m_new);
        float beta = exp(score - m_new);
        l_running = l_running * alpha + beta;

        uint slot = 0;
        for (uint d = lane; d < p.head_dim; d += 32) {
            acc[slot] = acc[slot] * alpha + beta * vh[d];
            slot++;
        }
        m_running = m_new;
    }

    float inv_l = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
    uint slot = 0;
    for (uint d = lane; d < p.head_dim; d += 32) {
        oh[d] = acc[slot] * inv_l;
        slot++;
    }
}

// ---------------------------------------------------------------------------
// 8. Add bias in-place: x[i] += bias[i] (Qwen2 / Qwen2.5 Q/K/V projections)
// ---------------------------------------------------------------------------
kernel void add_bias_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        x[gid] += bias[gid];
    }
}

// ---------------------------------------------------------------------------
// 9. Per-head RMSNorm in-place (Qwen3 / Qwen3.6 QK-Norm)
// x: [n_heads, head_dim], w: [head_dim] (shared across heads)
// Dispatch: grid=(n_heads, 1, 1), threadgroup=(min(256, next_pow2(head_dim)), 1, 1)
// ---------------------------------------------------------------------------
kernel void rmsnorm_heads_f32(
    device float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    constant RmsNormParams& p [[buffer(2)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    device float* xh = x + head * p.dim;
    float local_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tpg) {
        float v = xh[i];
        local_sq += v * v;
    }
    float sg_sum = simd_sum(local_sq);
    threadgroup float partial[8];
    if (lane == 0) partial[sgitg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_sg = (tpg + 31) / 32;
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < n_sg; ++s) tot += partial[s];
        partial[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = partial[0];
    for (uint i = tid; i < p.dim; i += tpg) {
        xh[i] = xh[i] * inv_rms * w[i];
    }
}

// ---------------------------------------------------------------------------
// 10. Copy K and V into GPU KV cache slot `pos` without CPU sync
// ---------------------------------------------------------------------------
struct KvWriteParams {
    uint kv_dim;
    uint pos;
    uint rows;
};

kernel void kv_cache_write_f32(
    device const float* k_in [[buffer(0)]],
    device const float* v_in [[buffer(1)]],
    device float* k_cache [[buffer(2)]],
    device float* v_cache [[buffer(3)]],
    constant KvWriteParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.kv_dim * p.rows) {
        ulong dst = (ulong)p.pos * (ulong)p.kv_dim + gid;
        k_cache[dst] = k_in[gid];
        v_cache[dst] = v_in[gid];
    }
}

// ---------------------------------------------------------------------------
// 11. GGML Q4_K decode GEMV (144 bytes / 256 elements)
// 1 simdgroup (32 lanes) per output row; 4 rows per threadgroup.
// ---------------------------------------------------------------------------
inline void get_scale_min_k4_metal(uint j, device const uchar* q, thread uchar& sc, thread uchar& mn) {
    if (j < 4) {
        sc = q[j] & 63u;
        mn = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

kernel void q4_k_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;

    uint n_blocks = p.in_dim / 256;
    uint row_bytes = n_blocks * 144;
    device const uchar* row_ptr = w_bytes + (ulong)row * (ulong)row_bytes;

    // 8 lanes per 256-elem super-block -> 4 super-blocks in parallel across 32 lanes.
    // Each lane decodes 1 chunk half (16 bytes -> 32 weights) with vectorized float4 loads.
    uint b0 = lane >> 3;        // 0..3
    uint sub = lane & 7u;       // 0..7
    uint chunk = sub >> 1;      // 0..3
    uint l_off = (sub & 1u) * 16; // 0 or 16
    uint is = chunk * 2;

    float acc = 0.0f;
    for (uint b = b0; b < n_blocks; b += 4) {
        device const uchar* bp = row_ptr + (ulong)b * 144;
        float d = float(*reinterpret_cast<device const half*>(bp));
        float dmin = float(*reinterpret_cast<device const half*>(bp + 2));
        device const uchar* scales = bp + 4;

        uchar sc1, m1, sc2, m2;
        get_scale_min_k4_metal(is, scales, sc1, m1);
        get_scale_min_k4_metal(is + 1, scales, sc2, m2);
        float d1 = d * float(sc1);
        float min1 = dmin * float(m1);
        float d2 = d * float(sc2);
        float min2 = dmin * float(m2);

        device const uchar* q = bp + 16 + chunk * 32 + l_off;
        device const float4* x0_4 = reinterpret_cast<device const float4*>(x + b * 256 + chunk * 64 + l_off);
        device const float4* x1_4 = reinterpret_cast<device const float4*>(x + b * 256 + chunk * 64 + 32 + l_off);

        float sum1 = 0.0f, sum_x1 = 0.0f;
        float sum2 = 0.0f, sum_x2 = 0.0f;
        for (uint k = 0; k < 4; ++k) {
            uchar q0 = q[k * 4];
            uchar q1 = q[k * 4 + 1];
            uchar q2 = q[k * 4 + 2];
            uchar q3 = q[k * 4 + 3];
            float4 xv0 = x0_4[k];
            float4 xv1 = x1_4[k];
            float4 lo = float4(q0 & 0x0Fu, q1 & 0x0Fu, q2 & 0x0Fu, q3 & 0x0Fu);
            float4 hi = float4(q0 >> 4, q1 >> 4, q2 >> 4, q3 >> 4);
            sum1 += dot(lo, xv0);
            sum_x1 += xv0.x + xv0.y + xv0.z + xv0.w;
            sum2 += dot(hi, xv1);
            sum_x2 += xv1.x + xv1.y + xv1.z + xv1.w;
        }
        acc += (d1 * sum1 - min1 * sum_x1) + (d2 * sum2 - min2 * sum_x2);
    }

    float total = simd_sum(acc);
    if (lane == 0) {
        y[row] = total;
    }
}

// ---------------------------------------------------------------------------
// 12. GGML Q6_K decode GEMV (210 bytes / 256 elements)
// ---------------------------------------------------------------------------
kernel void q6_k_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;

    uint n_blocks = p.in_dim / 256;
    uint row_bytes = n_blocks * 210;
    device const uchar* row_ptr = w_bytes + (ulong)row * (ulong)row_bytes;

    // 8 lanes per 256-elem super-block -> 4 super-blocks in parallel across 32 lanes.
    // Each lane handles 8 consecutive l indices (32 weights) with constant scale index `is`.
    uint b0 = lane >> 3;          // 0..3
    uint sub = lane & 7u;         // 0..7
    uint half_idx = sub >> 2;     // 0..1
    uint l_base = (sub & 3u) * 8; // 0, 8, 16, 24
    uint is = l_base >> 4;        // 0 for 0/8, 1 for 16/24

    float acc = 0.0f;
    for (uint b = b0; b < n_blocks; b += 4) {
        device const uchar* bp = row_ptr + (ulong)b * 210;
        device const uchar* qlh = bp + half_idx * 64 + l_base;
        device const uchar* qhh = bp + 128 + half_idx * 32 + l_base;
        device const int8_t* sch = reinterpret_cast<device const int8_t*>(bp + 192) + half_idx * 8;
        float d = float(*reinterpret_cast<device const half*>(bp + 208));
        device const float* xh = x + b * 256 + half_idx * 128 + l_base;

        float s0 = d * float(sch[is]);
        float s1 = d * float(sch[is + 2]);
        float s2 = d * float(sch[is + 4]);
        float s3 = d * float(sch[is + 6]);

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (uint j = 0; j < 8; ++j) {
            uchar ql0 = qlh[j];
            uchar ql1 = qlh[j + 32];
            uchar qhv = qhh[j];
            sum0 += float(int((ql0 & 0x0Fu) | ((qhv & 0x03u) << 4)) - 32) * xh[j];
            sum1 += float(int((ql1 & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4)) - 32) * xh[j + 32];
            sum2 += float(int((ql0 >> 4)    | (((qhv >> 4) & 0x03u) << 4)) - 32) * xh[j + 64];
            sum3 += float(int((ql1 >> 4)    | (((qhv >> 6) & 0x03u) << 4)) - 32) * xh[j + 96];
        }
        acc += s0 * sum0 + s1 * sum1 + s2 * sum2 + s3 * sum3;
    }

    float total = simd_sum(acc);
    if (lane == 0) {
        y[row] = total;
    }
}

// Q5 kernels: one simdgroup per row, lanes cooperate within each block.
// Unpack in registers while reading the original mmap-backed GGUF weights.
kernel void q5_0_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;
    uint blocks = p.in_dim / 32;
    device const uchar* rp = w_bytes + ulong(row) * ulong(blocks) * 22;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* bp = rp + ulong(b) * 22;
        float d = float(*reinterpret_cast<device const half*>(bp));
        uint low = (bp[6 + lane % 16] >> (4 * (lane / 16))) & 15u;
        uint high = (bp[2 + lane / 8] >> (lane % 8)) & 1u;
        float weight = d * float(int(low + high * 16) - 16);
        acc += weight * x[b * 32 + lane];
    }
    float total = simd_sum(acc);
    if (lane == 0) y[row] = total;
}

kernel void q5_1_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;
    uint blocks = p.in_dim / 32;
    device const uchar* rp = w_bytes + ulong(row) * ulong(blocks) * 24;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* bp = rp + ulong(b) * 24;
        float d = float(*reinterpret_cast<device const half*>(bp));
        uint low = (bp[8 + lane % 16] >> (4 * (lane / 16))) & 15u;
        uint high = (bp[4 + lane / 8] >> (lane % 8)) & 1u;
        float minimum = float(*reinterpret_cast<device const half*>(bp + 2));
        float weight = d * float(low + high * 16) + minimum;
        acc += weight * x[b * 32 + lane];
    }
    float total = simd_sum(acc);
    if (lane == 0) y[row] = total;
}

kernel void q5_k_gemv_f32(
    device const uchar* w_bytes [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;
    uint blocks = p.in_dim / 256;
    device const uchar* rp = w_bytes + ulong(row) * ulong(blocks) * 176;
    float acc = 0.0f;
    for (uint b = 0; b < blocks; ++b) {
        device const uchar* bp = rp + ulong(b) * 176;
        float d = float(*reinterpret_cast<device const half*>(bp));
        float dmin = float(*reinterpret_cast<device const half*>(bp + 2));
        uint high = bp[16 + lane];
        for (uint group = 0; group < 8; ++group) {
            uchar scale, minimum;
            get_scale_min_k4_metal(group, bp + 4, scale, minimum);
            uint low = (bp[48 + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15u;
            uint quant = low + ((high >> group) & 1u) * 16;
            float weight = (d * float(scale)) * float(quant) - dmin * float(minimum);
            acc += weight * x[b * 256 + group * 32 + lane];
        }
    }
    float total = simd_sum(acc);
    if (lane == 0) y[row] = total;
}

// ---------------------------------------------------------------------------
// 13. FP16 & FP32 decode GEMV (used for unquantized lm_head / small projections)
// ---------------------------------------------------------------------------
kernel void f16_gemv_f32(
    device const half* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;
    device const half* row_ptr = w + (ulong)row * (ulong)p.in_dim;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_dim; i += 32) {
        acc += float(row_ptr[i]) * x[i];
    }
    float total = simd_sum(acc);
    if (lane == 0) y[row] = total;
}

kernel void f32_gemv_f32(
    device const float* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GemvParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4 + sgitg;
    if (row >= p.out_dim) return;
    device const float* row_ptr = w + (ulong)row * (ulong)p.in_dim;
    float acc = 0.0f;
    for (uint i = lane; i < p.in_dim; i += 32) {
        acc += row_ptr[i] * x[i];
    }
    float total = simd_sum(acc);
    if (lane == 0) y[row] = total;
}

// Prefill staging: only the current projection is expanded, never the whole model.
// W is GGUF row-major [N,K]; GEMM needs half [K,N]. Float arithmetic before
// the final half cast matches the CPU dequantizers (subject to FP16 rounding).
struct PrefillPackParams { uint kind; uint N; uint K; };
inline float prefill_weight(device const uchar* w, uint kind, uint i) {
    if (kind == 4) return float(reinterpret_cast<device const half*>(w)[i]);
    if (kind == 5) return reinterpret_cast<device const float*>(w)[i];
    if (kind == 0 || kind == 1 || kind == 6 || kind == 8) {
        uint bytes = kind == 0 ? 34 : (kind == 1 ? 18 : (kind == 6 ? 22 : 24));
        device const uchar* b = w + (i / 32) * bytes;
        uint j = i % 32;
        float d = float(*reinterpret_cast<device const half*>(b));
        if (kind == 0) return d * float(reinterpret_cast<device const char*>(b + 2)[j]);
        uint qoff = kind == 1 ? 2 : (kind == 6 ? 6 : 8);
        int q = (b[qoff + j % 16] >> (4 * (j / 16))) & 15;
        if (kind == 1) return d * float(q - 8);
        uint hoff = kind == 6 ? 2 : 4;
        q += ((b[hoff + j / 8] >> (j % 8)) & 1) * 16;
        return kind == 6 ? d * float(q - 16)
                         : d * float(q) + float(*reinterpret_cast<device const half*>(b + 2));
    }
    uint bytes = kind == 2 ? 144 : (kind == 7 ? 176 : 210);
    device const uchar* b = w + (i / 256) * bytes;
    uint j = i % 256;
    if (kind == 2 || kind == 7) {
        float d = float(*reinterpret_cast<device const half*>(b));
        float dm = float(*reinterpret_cast<device const half*>(b + 2));
        uint group = j / 32, lane = j % 32;
        uchar sc, mn;
        get_scale_min_k4_metal(group, b + 4, sc, mn);
        uint qoff = kind == 2 ? 16 : 48;
        uint q = (b[qoff + (group / 2) * 32 + lane] >> (4 * (group % 2))) & 15;
        if (kind == 7) q += ((b[16 + lane] >> group) & 1) * 16;
        return (d * float(sc)) * float(q) - dm * float(mn);
    }
    uint h = j / 128, group = (j % 128) / 32, lane = j % 32;
    uint low = (b[h * 64 + (group % 2) * 32 + lane] >> (4 * (group / 2))) & 15;
    uint high = (b[128 + h * 32 + lane] >> (2 * group)) & 3;
    int q = int(low + high * 16) - 32;
    float d = float(*reinterpret_cast<device const half*>(b + 208));
    int sc = reinterpret_cast<device const char*>(b + 192)[h * 8 + group * 2 + lane / 16];
    return d * float(sc) * float(q);
}

kernel void prefill_pack_weights(
    device const uchar* w [[buffer(0)]], device half* out [[buffer(1)]],
    constant PrefillPackParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.N * p.K) return;
    uint k = gid / p.N, n = gid % p.N;
    out[gid] = half(prefill_weight(w, p.kind, n * p.K + k));
}

kernel void prefill_cast_f16(
    device const float* x [[buffer(0)]], device half* out [[buffer(1)]],
    constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]
) {
    if (gid < n) out[gid] = half(x[gid]);
}

// ---------------------------------------------------------------------------
// Broadcast row bias in-place for batched prefill: x[gid] += bias[gid % bias_dim]
// ---------------------------------------------------------------------------
struct BiasRowsParams {
    uint total_n;
    uint bias_dim;
};

kernel void add_bias_rows_f32(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasRowsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.total_n) {
        x[gid] += bias[gid % p.bias_dim];
    }
}
