#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

// Universal Apple Silicon (M1-M5) Metal 3 simdgroup_matrix FP16 -> FP32 GEMM.
// Computes C[M, N] = A[M, K] * B[K, N] (all row-major).
// Tile: 32x32 output per threadgroup using 4 simdgroups (2x2 grid of 16x16 subtiles).
kernel void gemm_f16_metal3(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    const uint block_m = tgid.y * BM;
    const uint block_n = tgid.x * BN;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BK * BN];

    const uint sg_row = (sgitg >> 1) * 16; // 0 or 16
    const uint sg_col = (sgitg & 1) * 16;  // 0 or 16

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Cooperative load: 128 threads load 32x32 = 1024 halfs (8 halfs/thread)
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gm = block_m + r;
            uint gk = k0 + c;
            As[idx] = (gm < p.M && gk < p.K) ? A[gm * p.K + gk] : half(0.0h);
        }
        for (uint idx = tid; idx < BK * BN; idx += 128) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gk = k0 + r;
            uint gn = block_n + c;
            Bs[idx] = (gk < p.K && gn < p.N) ? B[gk * p.N + gn] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a_frag[i], &As[(sg_row + i * 8) * BK + kk], BK);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(b_frag[j], &Bs[kk * BN + (sg_col + j * 8)], BN);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via threadgroup staging to safely handle arbitrary non-multiple M, N
    threadgroup float Cs[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], &Cs[(sg_row + i * 8) * BN + (sg_col + j * 8)], BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = block_m + r;
        uint gn = block_n + c;
        if (gm < p.M && gn < p.N) {
            C[gm * p.N + gn] = Cs[idx];
        }
    }
}
