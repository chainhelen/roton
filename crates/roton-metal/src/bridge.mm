#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

struct RotonDeviceInfo {
    char name[128];
    uint64_t recommended_working_set_bytes;
    uint64_t physical_memory_bytes;
    int32_t has_unified_memory;
    int32_t supports_metal4;
    int32_t gpu_family; // 9 = Apple9 (M3/M4), 10 = Apple10 (M5)
};

struct RotonGemmResult {
    int32_t ok;
    double avg_gpu_ms;
    double avg_wall_ms;
    char error_msg[256];
};

struct GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

static bool is_macos_26_or_newer() {
    NSOperatingSystemVersion v = [[NSProcessInfo processInfo] operatingSystemVersion];
    return v.majorVersion >= 26;
}

static void copy_err(char* dst, size_t cap, NSString* msg) {
    if (!dst || cap == 0) return;
    const char* s = msg ? [msg UTF8String] : "unknown Metal error";
    if (!s) s = "unknown Metal error";
    strncpy(dst, s, cap - 1);
    dst[cap - 1] = '\0';
}

extern "C" int32_t roton_metal_probe(RotonDeviceInfo* out) {
    @autoreleasepool {
        if (!out) return -1;
        memset(out, 0, sizeof(*out));

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -2;

        const char* name = [[dev name] UTF8String];
        if (name) {
            strncpy(out->name, name, sizeof(out->name) - 1);
        }
        out->recommended_working_set_bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
        out->physical_memory_bytes = (uint64_t)[[NSProcessInfo processInfo] physicalMemory];
        out->has_unified_memory = [dev hasUnifiedMemory] ? 1 : 0;

        int32_t family = 7;
        if ([dev supportsFamily:MTLGPUFamilyApple8]) family = 8;
        if ([dev supportsFamily:MTLGPUFamilyApple9]) family = 9;
        if (is_macos_26_or_newer()) {
            // MTLGPUFamilyApple10 raw value is 1010 on macOS 26+
            if ([dev supportsFamily:(MTLGPUFamily)1010]) family = 10;
            out->supports_metal4 = 1;
        }
        out->gpu_family = family;
        return 0;
    }
}

extern "C" void roton_metal_run_gemm(
    const char* msl_source,
    const char* fn_name,
    int32_t use_msl4,
    uint32_t tile_m,
    uint32_t tile_n,
    const uint16_t* a_f16,
    const uint16_t* b_f16,
    float* c_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    RotonGemmResult* out
) {
    @autoreleasepool {
        memset(out, 0, sizeof(*out));
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            copy_err(out->error_msg, sizeof(out->error_msg), @"no default Metal device");
            return;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (use_msl4) {
            if (!is_macos_26_or_newer()) {
                copy_err(out->error_msg, sizeof(out->error_msg), @"Metal 4 requires macOS 26+");
                return;
            }
            // MTLLanguageVersion4_0 = (4 << 16)
            opts.languageVersion = (MTLLanguageVersion)(4u << 16);
        } else {
            // MTLLanguageVersion3_1 = (3 << 16) + 1
            opts.languageVersion = (MTLLanguageVersion)((3u << 16) + 1u);
        }

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:msl_source];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            copy_err(out->error_msg, sizeof(out->error_msg), err ? [err localizedDescription] : @"shader compile failed");
            return;
        }

        NSString* name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            copy_err(out->error_msg, sizeof(out->error_msg), @"kernel function not found");
            return;
        }

        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            copy_err(out->error_msg, sizeof(out->error_msg), err ? [err localizedDescription] : @"pipeline creation failed");
            return;
        }

        const size_t bytes_a = (size_t)M * (size_t)K * sizeof(uint16_t);
        const size_t bytes_b = (size_t)K * (size_t)N * sizeof(uint16_t);
        const size_t bytes_c = (size_t)M * (size_t)N * sizeof(float);

        id<MTLBuffer> buf_a = [dev newBufferWithBytes:a_f16 length:bytes_a options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [dev newBufferWithBytes:b_f16 length:bytes_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_c = [dev newBufferWithLength:bytes_c options:MTLResourceStorageModeShared];
        if (!buf_a || !buf_b || !buf_c) {
            copy_err(out->error_msg, sizeof(out->error_msg), @"buffer allocation failed");
            return;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        GemmParams params{M, N, K};
        const NSUInteger simd_w = [pso threadExecutionWidth];
        const MTLSize tg = MTLSizeMake((N + tile_n - 1) / tile_n, (M + tile_m - 1) / tile_m, 1);
        const MTLSize tptg = MTLSizeMake(simd_w * 4, 1, 1);

        auto dispatch_once = [&](double* gpu_ms_out, double* wall_ms_out) -> bool {
            CFTimeInterval t0 = CFAbsoluteTimeGetCurrent();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf_a offset:0 atIndex:0];
            [enc setBuffer:buf_b offset:0 atIndex:1];
            [enc setBuffer:buf_c offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:tg threadsPerThreadgroup:tptg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            CFTimeInterval t1 = CFAbsoluteTimeGetCurrent();

            if ([cb status] != MTLCommandBufferStatusCompleted) {
                copy_err(out->error_msg, sizeof(out->error_msg), cb.error ? [cb.error localizedDescription] : @"command buffer error");
                return false;
            }
            if (gpu_ms_out) {
                double g0 = [cb GPUStartTime];
                double g1 = [cb GPUEndTime];
                *gpu_ms_out = (g1 > g0) ? (g1 - g0) * 1000.0 : (t1 - t0) * 1000.0;
            }
            if (wall_ms_out) {
                *wall_ms_out = (t1 - t0) * 1000.0;
            }
            return true;
        };

        for (uint32_t i = 0; i < warmup_iters; ++i) {
            if (!dispatch_once(nullptr, nullptr)) return;
        }

        double total_gpu = 0.0;
        double total_wall = 0.0;
        uint32_t iters = bench_iters > 0 ? bench_iters : 1;
        for (uint32_t i = 0; i < iters; ++i) {
            double g = 0.0, w = 0.0;
            if (!dispatch_once(&g, &w)) return;
            total_gpu += g;
            total_wall += w;
        }

        if (c_f32) {
            memcpy(c_f32, [buf_c contents], bytes_c);
        }
        out->ok = 1;
        out->avg_gpu_ms = total_gpu / (double)iters;
        out->avg_wall_ms = total_wall / (double)iters;
    }
}
