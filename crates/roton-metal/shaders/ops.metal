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
    uint neox; // 0 = interleaved (2i, 2i+1), 1 = NeoX half-split (i, i + head_dim/2)
};

kernel void rope_f32(
    device float* x [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint head [[threadgroup_position_in_grid]],
    uint pair_idx [[thread_index_in_threadgroup]]
) {
    uint half_dim = p.head_dim / 2;
    if (pair_idx >= half_dim) return;

    float freq = pow(p.theta, -2.0f * float(pair_idx) / float(p.head_dim));
    float angle = float(p.pos) * freq;
    float c = cos(angle);
    float s = sin(angle);

    device float* h = x + head * p.head_dim;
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
        device const uchar* bp = row_ptr + b * 34;
        half d_h = *reinterpret_cast<device const half*>(bp);
        float d = float(d_h);
        device const int8_t* qs = reinterpret_cast<device const int8_t*>(bp + 2);
        device const float* xb = x + b * 32;

        float sum = 0.0f;
        for (uint i = 0; i < 32; i += 4) {
            sum += float(qs[i])     * xb[i]
                 + float(qs[i + 1]) * xb[i + 1]
                 + float(qs[i + 2]) * xb[i + 2]
                 + float(qs[i + 3]) * xb[i + 3];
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
    uint head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (head >= p.n_heads) return;
    uint group = p.n_heads / p.n_kv_heads;
    uint kv_head = head / group;
    uint kv_stride = p.n_kv_heads * p.head_dim;

    device const float* qh = q + head * p.head_dim;
    device float* oh = out + head * p.head_dim;

    // Supports head_dim up to 256 (8 floats per lane across 32 lanes)
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_running = -INFINITY;
    float l_running = 0.0f;

    for (uint t = 0; t < p.seq_len; ++t) {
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
