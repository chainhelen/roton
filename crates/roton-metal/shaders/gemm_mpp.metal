#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmParams {
    uint M;
    uint N;
    uint K;
};

// Metal 4 / MetalPerformancePrimitives (macOS 26+) matmul2d FP16 -> FP32 GEMM.
// Dispatches to Apple M5 GPU Neural Accelerators when available.
// Tile: 64x32 output per threadgroup across 4 simdgroups (128 threads).
kernel void gemm_f16_mpp(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        32,
        static_cast<int>(dynamic_extent),
        false,
        false,
        false,
        matmul2d_descriptor::mode::multiply
    );

    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(A),
        dextents<int32_t, 2>(static_cast<int32_t>(p.K), static_cast<int32_t>(p.M))
    );
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(B),
        dextents<int32_t, 2>(static_cast<int32_t>(p.N), static_cast<int32_t>(p.K))
    );
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C,
        dextents<int32_t, 2>(static_cast<int32_t>(p.N), static_cast<int32_t>(p.M))
    );

    const int32_t m0 = static_cast<int32_t>(tgid.y * 64);
    const int32_t n0 = static_cast<int32_t>(tgid.x * 32);

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(n0, 0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

// Metal 4 / MPP W8A16 mixed-precision GEMM: half[M, K] * int8_t[K, N] -> float[M, N].
// Enables hardware-accelerated quantized prefill directly from int8 weights on Apple M5.
kernel void gemm_w8a16_mpp(
    device const half* A [[buffer(0)]],
    device const int8_t* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        32,
        static_cast<int>(dynamic_extent),
        false,
        false,
        false,
        matmul2d_descriptor::mode::multiply
    );

    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device half*>(A),
        dextents<int32_t, 2>(static_cast<int32_t>(p.K), static_cast<int32_t>(p.M))
    );
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device int8_t*>(B),
        dextents<int32_t, 2>(static_cast<int32_t>(p.N), static_cast<int32_t>(p.K))
    );
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        C,
        dextents<int32_t, 2>(static_cast<int32_t>(p.N), static_cast<int32_t>(p.M))
    );

    const int32_t m0 = static_cast<int32_t>(tgid.y * 64);
    const int32_t n0 = static_cast<int32_t>(tgid.x * 32);

    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(n0, 0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}
