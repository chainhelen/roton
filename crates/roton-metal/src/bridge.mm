#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

struct RotonDeviceInfo {
    char name[128];
    uint64_t recommended_working_set_bytes;
    uint64_t physical_memory_bytes;
    int32_t has_unified_memory;
    int32_t supports_metal4;
    int32_t gpu_family;
};

struct RotonTimingResult {
    int32_t ok;
    double avg_gpu_ms;
    double avg_wall_ms;
    char error_msg[256];
};

struct GemmParams { uint32_t M; uint32_t N; uint32_t K; };
struct RmsNormParams { uint32_t dim; float eps; };
struct RopeParams { uint32_t head_dim; uint32_t pos; float theta; uint32_t n_heads; uint32_t neox; };
struct SwiGluParams { uint32_t n; float clamp_limit; };
struct GemvParams { uint32_t out_dim; uint32_t in_dim; };
struct AttnDecodeParams { uint32_t n_heads; uint32_t n_kv_heads; uint32_t head_dim; uint32_t seq_len; float scale; };
struct BiasRowsParams { uint32_t total_n; uint32_t bias_dim; };
struct KvWriteParams { uint32_t kv_dim; uint32_t pos; uint32_t rows; };
struct PrefillPackParams { uint32_t kind; uint32_t N; uint32_t K; };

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

struct RotonMetalCtx {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> batch_cb;
    id<MTLComputeCommandEncoder> batch_enc;

    id<MTLComputePipelineState> pso_prefill_pack;
    id<MTLComputePipelineState> pso_prefill_cast;
    id<MTLComputePipelineState> pso_gemm_m3;
    id<MTLComputePipelineState> pso_gemm_mpp_f16;
    id<MTLComputePipelineState> pso_gemm_mpp_w8a16;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_rmsnorm_heads;
    id<MTLComputePipelineState> pso_rope;
    id<MTLComputePipelineState> pso_swiglu;
    id<MTLComputePipelineState> pso_add_residual;
    id<MTLComputePipelineState> pso_add_bias;
    id<MTLComputePipelineState> pso_add_bias_rows;
    id<MTLComputePipelineState> pso_kv_write;
    id<MTLComputePipelineState> pso_q8_0_gemv;
    id<MTLComputePipelineState> pso_q4_0_gemv;
    id<MTLComputePipelineState> pso_q4_k_gemv;
    id<MTLComputePipelineState> pso_q6_k_gemv;
    id<MTLComputePipelineState> pso_q5_0_gemv;
    id<MTLComputePipelineState> pso_q5_1_gemv;
    id<MTLComputePipelineState> pso_q5_k_gemv;
    id<MTLComputePipelineState> pso_f16_gemv;
    id<MTLComputePipelineState> pso_f32_gemv;
    id<MTLComputePipelineState> pso_gqa_decode;
    int32_t supports_metal4;
};

struct RotonMetalBuf {
    id<MTLBuffer> buf;
    size_t len;
};

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    NSString* fn_name,
    char* err_out,
    size_t err_cap
) {
    NSError* err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (!fn) {
        copy_err(err_out, err_cap, [NSString stringWithFormat:@"kernel not found: %@", fn_name]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        copy_err(err_out, err_cap, err ? [err localizedDescription] : @"pipeline creation failed");
        return nil;
    }
    return pso;
}

extern "C" int32_t roton_metal_probe(RotonDeviceInfo* out) {
    @autoreleasepool {
        if (!out) return -1;
        memset(out, 0, sizeof(*out));
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -2;

        const char* name = [[dev name] UTF8String];
        if (name) strncpy(out->name, name, sizeof(out->name) - 1);
        out->recommended_working_set_bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
        out->physical_memory_bytes = (uint64_t)[[NSProcessInfo processInfo] physicalMemory];
        out->has_unified_memory = [dev hasUnifiedMemory] ? 1 : 0;

        int32_t family = 7;
        if ([dev supportsFamily:MTLGPUFamilyApple8]) family = 8;
        if ([dev supportsFamily:MTLGPUFamilyApple9]) family = 9;
        if (is_macos_26_or_newer()) {
            if ([dev supportsFamily:(MTLGPUFamily)1010]) family = 10;
            out->supports_metal4 = 1;
        }
        out->gpu_family = family;
        return 0;
    }
}

extern "C" RotonMetalCtx* roton_ctx_create(
    const char* ops_msl,
    const char* gemm_m3_msl,
    const char* gemm_mpp_msl,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            copy_err(err_out, err_cap, @"no default Metal device");
            return nullptr;
        }

        MTLCompileOptions* opts3 = [[MTLCompileOptions alloc] init];
        opts3.languageVersion = (MTLLanguageVersion)((3u << 16) + 1u);

        NSError* err = nil;
        id<MTLLibrary> lib_ops = [dev newLibraryWithSource:[NSString stringWithUTF8String:ops_msl]
                                                   options:opts3
                                                     error:&err];
        if (!lib_ops) {
            copy_err(err_out, err_cap, err ? [err localizedDescription] : @"ops.metal compile failed");
            return nullptr;
        }

        id<MTLLibrary> lib_m3 = [dev newLibraryWithSource:[NSString stringWithUTF8String:gemm_m3_msl]
                                                  options:opts3
                                                    error:&err];
        if (!lib_m3) {
            copy_err(err_out, err_cap, err ? [err localizedDescription] : @"gemm_metal3.metal compile failed");
            return nullptr;
        }

        auto* ctx = new RotonMetalCtx();
        ctx->dev = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->batch_cb = nil;
        ctx->batch_enc = nil;
        ctx->supports_metal4 = 0;

        ctx->pso_prefill_pack = make_pso(dev, lib_ops, @"prefill_pack_weights", err_out, err_cap);
        ctx->pso_prefill_cast = make_pso(dev, lib_ops, @"prefill_cast_f16", err_out, err_cap);
        ctx->pso_gemm_m3 = make_pso(dev, lib_m3, @"gemm_f16_metal3", err_out, err_cap);
        ctx->pso_rmsnorm = make_pso(dev, lib_ops, @"rmsnorm_f32", err_out, err_cap);
        ctx->pso_rmsnorm_heads = make_pso(dev, lib_ops, @"rmsnorm_heads_f32", err_out, err_cap);
        ctx->pso_rope = make_pso(dev, lib_ops, @"rope_f32", err_out, err_cap);
        ctx->pso_swiglu = make_pso(dev, lib_ops, @"swiglu_f32", err_out, err_cap);
        ctx->pso_add_residual = make_pso(dev, lib_ops, @"add_residual_f32", err_out, err_cap);
        ctx->pso_add_bias = make_pso(dev, lib_ops, @"add_bias_f32", err_out, err_cap);
        ctx->pso_add_bias_rows = make_pso(dev, lib_ops, @"add_bias_rows_f32", err_out, err_cap);
        ctx->pso_kv_write = make_pso(dev, lib_ops, @"kv_cache_write_f32", err_out, err_cap);
        ctx->pso_q8_0_gemv = make_pso(dev, lib_ops, @"q8_0_gemv_f32", err_out, err_cap);
        ctx->pso_q4_0_gemv = make_pso(dev, lib_ops, @"q4_0_gemv_f32", err_out, err_cap);
        ctx->pso_q4_k_gemv = make_pso(dev, lib_ops, @"q4_k_gemv_f32", err_out, err_cap);
        ctx->pso_q5_1_gemv = make_pso(dev, lib_ops, @"q5_1_gemv_f32", err_out, err_cap);
        ctx->pso_q5_0_gemv = make_pso(dev, lib_ops, @"q5_0_gemv_f32", err_out, err_cap);
        ctx->pso_q5_k_gemv = make_pso(dev, lib_ops, @"q5_k_gemv_f32", err_out, err_cap);
        ctx->pso_q6_k_gemv = make_pso(dev, lib_ops, @"q6_k_gemv_f32", err_out, err_cap);
        ctx->pso_f16_gemv = make_pso(dev, lib_ops, @"f16_gemv_f32", err_out, err_cap);
        ctx->pso_f32_gemv = make_pso(dev, lib_ops, @"f32_gemv_f32", err_out, err_cap);
        ctx->pso_gqa_decode = make_pso(dev, lib_ops, @"gqa_attention_decode_f32", err_out, err_cap);

        if (!ctx->pso_prefill_pack || !ctx->pso_prefill_cast || !ctx->pso_gemm_m3 || !ctx->pso_rmsnorm || !ctx->pso_rmsnorm_heads || !ctx->pso_rope ||
            !ctx->pso_swiglu || !ctx->pso_add_residual || !ctx->pso_add_bias || !ctx->pso_add_bias_rows || !ctx->pso_kv_write ||
            !ctx->pso_q8_0_gemv || !ctx->pso_q4_0_gemv || !ctx->pso_q4_k_gemv || !ctx->pso_q6_k_gemv ||
            !ctx->pso_q5_1_gemv || !ctx->pso_q5_0_gemv || !ctx->pso_q5_k_gemv ||
            !ctx->pso_f16_gemv || !ctx->pso_f32_gemv || !ctx->pso_gqa_decode) {
            delete ctx;
            return nullptr;
        }

        if (is_macos_26_or_newer() && gemm_mpp_msl) {
            MTLCompileOptions* opts4 = [[MTLCompileOptions alloc] init];
            opts4.languageVersion = (MTLLanguageVersion)(4u << 16);
            id<MTLLibrary> lib_mpp = [dev newLibraryWithSource:[NSString stringWithUTF8String:gemm_mpp_msl]
                                                       options:opts4
                                                         error:&err];
            if (lib_mpp) {
                ctx->pso_gemm_mpp_f16 = make_pso(dev, lib_mpp, @"gemm_f16_mpp", err_out, err_cap);
                ctx->pso_gemm_mpp_w8a16 = make_pso(dev, lib_mpp, @"gemm_w8a16_mpp", err_out, err_cap);
                if (ctx->pso_gemm_mpp_f16) ctx->supports_metal4 = 1;
            }
        }
        return ctx;
    }
}

extern "C" void roton_ctx_destroy(RotonMetalCtx* ctx) {
    @autoreleasepool {
        delete ctx;
    }
}

// Single-command-buffer batching: encode an entire Transformer decode step into ONE Metal submission!
extern "C" int32_t roton_batch_begin(RotonMetalCtx* ctx) {
    @autoreleasepool {
        if (!ctx || ctx->batch_cb != nil) return -1;
        ctx->batch_cb = [ctx->queue commandBuffer];
        ctx->batch_enc = [ctx->batch_cb computeCommandEncoder];
        return (ctx->batch_cb && ctx->batch_enc) ? 0 : -2;
    }
}

extern "C" void roton_batch_commit_wait(RotonMetalCtx* ctx, RotonTimingResult* out) {
    @autoreleasepool {
        memset(out, 0, sizeof(*out));
        if (!ctx || !ctx->batch_cb || !ctx->batch_enc) {
            copy_err(out->error_msg, sizeof(out->error_msg), @"no active Metal batch");
            return;
        }
        CFTimeInterval t0 = CFAbsoluteTimeGetCurrent();
        [ctx->batch_enc endEncoding];
        id<MTLCommandBuffer> cb = ctx->batch_cb;
        ctx->batch_enc = nil;
        ctx->batch_cb = nil;
        [cb commit];
        [cb waitUntilCompleted];
        CFTimeInterval t1 = CFAbsoluteTimeGetCurrent();

        if ([cb status] != MTLCommandBufferStatusCompleted) {
            copy_err(out->error_msg, sizeof(out->error_msg), cb.error ? [cb.error localizedDescription] : @"batch command error");
            return;
        }
        double g0 = [cb GPUStartTime];
        double g1 = [cb GPUEndTime];
        out->ok = 1;
        out->avg_gpu_ms = (g1 > g0) ? (g1 - g0) * 1000.0 : (t1 - t0) * 1000.0;
        out->avg_wall_ms = (t1 - t0) * 1000.0;
    }
}

extern "C" RotonMetalBuf* roton_buf_alloc(RotonMetalCtx* ctx, size_t len) {
    @autoreleasepool {
        if (!ctx || len == 0) return nullptr;
        id<MTLBuffer> b = [ctx->dev newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!b) return nullptr;
        auto* out = new RotonMetalBuf();
        out->buf = b;
        out->len = len;
        return out;
    }
}

extern "C" RotonMetalBuf* roton_buf_wrap_nocopy(RotonMetalCtx* ctx, void* page_aligned_ptr, size_t page_aligned_len) {
    @autoreleasepool {
        if (!ctx || !page_aligned_ptr || page_aligned_len == 0) return nullptr;
        id<MTLBuffer> b = [ctx->dev newBufferWithBytesNoCopy:page_aligned_ptr
                                                      length:page_aligned_len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (!b) return nullptr;
        auto* out = new RotonMetalBuf();
        out->buf = b;
        out->len = page_aligned_len;
        return out;
    }
}

extern "C" void* roton_buf_contents(RotonMetalBuf* b) {
    return b ? [b->buf contents] : nullptr;
}

extern "C" void roton_buf_destroy(RotonMetalBuf* b) {
    @autoreleasepool {
        delete b;
    }
}

static void dispatch_or_batch(
    RotonMetalCtx* ctx,
    uint32_t warmup,
    uint32_t iters,
    void (^encode)(id<MTLComputeCommandEncoder>),
    RotonTimingResult* out
) {
    memset(out, 0, sizeof(*out));
    if (ctx->batch_enc != nil && warmup == 0 && iters <= 1) {
        encode(ctx->batch_enc);
        out->ok = 1;
        return;
    }

    auto once = [&](double* gpu_ms, double* wall_ms) -> bool {
        CFTimeInterval t0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CFTimeInterval t1 = CFAbsoluteTimeGetCurrent();
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            copy_err(out->error_msg, sizeof(out->error_msg), cb.error ? [cb.error localizedDescription] : @"Metal command error");
            return false;
        }
        if (gpu_ms) {
            double g0 = [cb GPUStartTime];
            double g1 = [cb GPUEndTime];
            *gpu_ms = (g1 > g0) ? (g1 - g0) * 1000.0 : (t1 - t0) * 1000.0;
        }
        if (wall_ms) *wall_ms = (t1 - t0) * 1000.0;
        return true;
    };

    for (uint32_t i = 0; i < warmup; ++i) {
        if (!once(nullptr, nullptr)) return;
    }
    uint32_t n = iters > 0 ? iters : 1;
    double sum_g = 0.0, sum_w = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double g = 0.0, w = 0.0;
        if (!once(&g, &w)) return;
        sum_g += g;
        sum_w += w;
    }
    out->ok = 1;
    out->avg_gpu_ms = sum_g / (double)n;
    out->avg_wall_ms = sum_w / (double)n;
}

extern "C" void roton_op_gemm(
    RotonMetalCtx* ctx,
    int32_t mode,
    RotonMetalBuf* a,
    RotonMetalBuf* b,
    RotonMetalBuf* c,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t warmup,
    uint32_t iters,
    RotonTimingResult* out
) {
    @autoreleasepool {
        id<MTLComputePipelineState> pso = nil;
        uint32_t tm = 32, tn = 32;
        if (mode == 0) { pso = ctx->pso_gemm_m3; tm = 32; tn = 32; }
        else if (mode == 1) { pso = ctx->pso_gemm_mpp_f16; tm = 64; tn = 32; }
        else if (mode == 2) { pso = ctx->pso_gemm_mpp_w8a16; tm = 64; tn = 32; }
        if (!pso) {
            memset(out, 0, sizeof(*out));
            copy_err(out->error_msg, sizeof(out->error_msg), @"requested GEMM pipeline unavailable");
            return;
        }
        GemmParams params{M, N, K};
        const NSUInteger simd_w = [pso threadExecutionWidth];
        const MTLSize tg = MTLSizeMake((N + tn - 1) / tn, (M + tm - 1) / tm, 1);
        const MTLSize tptg = MTLSizeMake(simd_w * 4, 1, 1);
        dispatch_or_batch(ctx, warmup, iters, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBuffer:a->buf offset:0 atIndex:0];
            [enc setBuffer:b->buf offset:0 atIndex:1];
            [enc setBuffer:c->buf offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:tg threadsPerThreadgroup:tptg];
        }, out);
    }
}

extern "C" void roton_op_rmsnorm(
    RotonMetalCtx* ctx,
    RotonMetalBuf* x,
    RotonMetalBuf* w,
    size_t w_offset,
    RotonMetalBuf* y,
    uint32_t n_rows,
    uint32_t dim,
    float eps,
    RotonTimingResult* out
) {
    @autoreleasepool {
        RmsNormParams p{dim, eps};
        uint32_t threads = 256;
        if (dim < 256) {
            threads = ((dim + 31) / 32) * 32;
            if (threads < 32) threads = 32;
        }
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_rmsnorm];
            [enc setBuffer:x->buf offset:0 atIndex:0];
            [enc setBuffer:w->buf offset:w_offset atIndex:1];
            [enc setBuffer:y->buf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_rmsnorm_heads(
    RotonMetalCtx* ctx,
    RotonMetalBuf* x,
    RotonMetalBuf* w,
    size_t w_offset,
    uint32_t n_heads,
    uint32_t head_dim,
    float eps,
    RotonTimingResult* out
) {
    @autoreleasepool {
        RmsNormParams p{head_dim, eps};
        uint32_t threads = ((head_dim + 31) / 32) * 32;
        if (threads < 32) threads = 32;
        if (threads > 256) threads = 256;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_rmsnorm_heads];
            [enc setBuffer:x->buf offset:0 atIndex:0];
            [enc setBuffer:w->buf offset:w_offset atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_rope(
    RotonMetalCtx* ctx,
    RotonMetalBuf* x,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t pos,
    float theta,
    uint32_t neox,
    RotonTimingResult* out
) {
    @autoreleasepool {
        RopeParams p{head_dim, pos, theta, n_heads, neox};
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_rope];
            [enc setBuffer:x->buf offset:0 atIndex:0];
            [enc setBytes:&p length:sizeof(p) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(head_dim / 2, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_swiglu(
    RotonMetalCtx* ctx,
    RotonMetalBuf* gate,
    RotonMetalBuf* up,
    RotonMetalBuf* y,
    uint32_t n,
    float clamp_limit,
    RotonTimingResult* out
) {
    @autoreleasepool {
        SwiGluParams p{n, clamp_limit};
        uint32_t tg = (n + 255) / 256;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_swiglu];
            [enc setBuffer:gate->buf offset:0 atIndex:0];
            [enc setBuffer:up->buf offset:0 atIndex:1];
            [enc setBuffer:y->buf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_add_residual(
    RotonMetalCtx* ctx,
    RotonMetalBuf* dst,
    RotonMetalBuf* src,
    uint32_t n,
    RotonTimingResult* out
) {
    @autoreleasepool {
        uint32_t tg = (n + 255) / 256;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_add_residual];
            [enc setBuffer:dst->buf offset:0 atIndex:0];
            [enc setBuffer:src->buf offset:0 atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_add_bias(
    RotonMetalCtx* ctx,
    RotonMetalBuf* x,
    RotonMetalBuf* bias,
    size_t bias_offset,
    uint32_t n,
    RotonTimingResult* out
) {
    @autoreleasepool {
        uint32_t tg = (n + 255) / 256;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_add_bias];
            [enc setBuffer:x->buf offset:0 atIndex:0];
            [enc setBuffer:bias->buf offset:bias_offset atIndex:1];
            [enc setBytes:&n length:sizeof(n) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, out);
    }
}


extern "C" void roton_op_add_bias_rows(
    RotonMetalCtx* ctx,
    RotonMetalBuf* x,
    RotonMetalBuf* bias,
    size_t bias_offset,
    uint32_t total_n,
    uint32_t bias_dim,
    RotonTimingResult* out
) {
    @autoreleasepool {
        BiasRowsParams p{total_n, bias_dim};
        uint32_t tg = (total_n + 255) / 256;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_add_bias_rows];
            [enc setBuffer:x->buf offset:0 atIndex:0];
            [enc setBuffer:bias->buf offset:bias_offset atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_kv_write(
    RotonMetalCtx* ctx,
    RotonMetalBuf* k_in,
    RotonMetalBuf* v_in,
    RotonMetalBuf* k_cache,
    RotonMetalBuf* v_cache,
    uint32_t kv_dim,
    uint32_t pos,
    RotonTimingResult* out
) {
    @autoreleasepool {
        KvWriteParams p{kv_dim, pos, 1};
        uint32_t tg = (kv_dim + 255) / 256;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_kv_write];
            [enc setBuffer:k_in->buf offset:0 atIndex:0];
            [enc setBuffer:v_in->buf offset:0 atIndex:1];
            [enc setBuffer:k_cache->buf offset:0 atIndex:2];
            [enc setBuffer:v_cache->buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_quant_gemv(
    RotonMetalCtx* ctx,
    int32_t quant_kind, // 0=Q8_0, 1=Q4_0, 2=Q4_K, 3=Q6_K, 4=F16, 5=F32, 6=Q5_0, 7=Q5_K, 8=Q5_1
    RotonMetalBuf* w,
    size_t w_byte_offset,
    RotonMetalBuf* x,
    RotonMetalBuf* y,
    uint32_t out_dim,
    uint32_t in_dim,
    uint32_t warmup,
    uint32_t iters,
    RotonTimingResult* out
) {
    @autoreleasepool {
        id<MTLComputePipelineState> pso = nil;
        switch (quant_kind) {
            case 0: pso = ctx->pso_q8_0_gemv; break;
            case 1: pso = ctx->pso_q4_0_gemv; break;
            case 2: pso = ctx->pso_q4_k_gemv; break;
            case 3: pso = ctx->pso_q6_k_gemv; break;
            case 4: pso = ctx->pso_f16_gemv; break;
            case 5: pso = ctx->pso_f32_gemv; break;
            case 6: pso = ctx->pso_q5_0_gemv; break;
            case 7: pso = ctx->pso_q5_k_gemv; break;
            case 8: pso = ctx->pso_q5_1_gemv; break;
            default:
                memset(out, 0, sizeof(*out));
                copy_err(out->error_msg, sizeof(out->error_msg), @"unsupported GEMV quant kind");
                return;
        }
        GemvParams p{out_dim, in_dim};
        uint32_t tg = (out_dim + 3) / 4;
        dispatch_or_batch(ctx, warmup, iters, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso];
            [enc setBuffer:w->buf offset:w_byte_offset atIndex:0];
            [enc setBuffer:x->buf offset:0 atIndex:1];
            [enc setBuffer:y->buf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_gqa_decode(
    RotonMetalCtx* ctx,
    RotonMetalBuf* q,
    RotonMetalBuf* k_cache,
    RotonMetalBuf* v_cache,
    RotonMetalBuf* y,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t seq_len,
    float scale,
    RotonTimingResult* out
) {
    @autoreleasepool {
        AttnDecodeParams p{n_heads, n_kv_heads, head_dim, seq_len, scale};
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_gqa_decode];
            [enc setBuffer:q->buf offset:0 atIndex:0];
            [enc setBuffer:k_cache->buf offset:0 atIndex:1];
            [enc setBuffer:v_cache->buf offset:0 atIndex:2];
            [enc setBuffer:y->buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }, out);
    }
}

extern "C" int32_t roton_has_mpp(RotonMetalCtx* ctx) {
    return ctx->pso_gemm_mpp_f16 != nil;
}

extern "C" void roton_op_prefill_pack(
    RotonMetalCtx* ctx, uint32_t kind, RotonMetalBuf* w, size_t w_offset,
    RotonMetalBuf* x, RotonMetalBuf* a, RotonMetalBuf* b,
    uint32_t M, uint32_t N, uint32_t K, RotonTimingResult* out
) {
    @autoreleasepool {
        PrefillPackParams p{kind, N, K};
        uint32_t count = M * K;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_prefill_cast];
            [enc setBuffer:x->buf offset:0 atIndex:0];
            [enc setBuffer:a->buf offset:0 atIndex:1];
            [enc setBytes:&count length:sizeof(count) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((count + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ctx->pso_prefill_pack];
            [enc setBuffer:w->buf offset:w_offset atIndex:0];
            [enc setBuffer:b->buf offset:0 atIndex:1];
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((N * K + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }, out);
    }
}

extern "C" void roton_op_prefill_attention(
    RotonMetalCtx* ctx, RotonMetalBuf* q, RotonMetalBuf* k, RotonMetalBuf* v,
    RotonMetalBuf* kc, RotonMetalBuf* vc, RotonMetalBuf* y,
    uint32_t rows, uint32_t pos, uint32_t heads, uint32_t kv_heads,
    uint32_t hd, float theta, uint32_t neox, RotonTimingResult* out
) {
    @autoreleasepool {
        RopeParams rq{hd, pos, theta, heads, neox};
        RopeParams rk{hd, pos, theta, kv_heads, neox};
        KvWriteParams kw{kv_heads * hd, pos, rows};
        AttnDecodeParams attn{heads, kv_heads, hd, pos + 1, 1.0f / sqrtf(float(hd))};
        uint32_t count = rows * kv_heads * hd;
        dispatch_or_batch(ctx, 0, 1, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:ctx->pso_rope];
            [enc setBuffer:q->buf offset:0 atIndex:0];
            [enc setBytes:&rq length:sizeof(rq) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(hd / 2, 1, 1)];
            [enc setBuffer:k->buf offset:0 atIndex:0];
            [enc setBytes:&rk length:sizeof(rk) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(kv_heads, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(hd / 2, 1, 1)];
            [enc setComputePipelineState:ctx->pso_kv_write];
            [enc setBuffer:k->buf offset:0 atIndex:0];
            [enc setBuffer:v->buf offset:0 atIndex:1];
            [enc setBuffer:kc->buf offset:0 atIndex:2];
            [enc setBuffer:vc->buf offset:0 atIndex:3];
            [enc setBytes:&kw length:sizeof(kw) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((count + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc setComputePipelineState:ctx->pso_gqa_decode];
            [enc setBuffer:q->buf offset:0 atIndex:0];
            [enc setBuffer:kc->buf offset:0 atIndex:1];
            [enc setBuffer:vc->buf offset:0 atIndex:2];
            [enc setBuffer:y->buf offset:0 atIndex:3];
            [enc setBytes:&attn length:sizeof(attn) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(heads, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }, out);
    }
}
