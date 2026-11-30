#[cfg(target_os = "macos")]
pub mod gguf_runner;
#[cfg(target_os = "macos")]
pub mod transformer;

use std::ffi::{CStr, CString};
use std::fmt;
use std::slice;

use roton_core::quant::GgmlType;

const SHADER_OPS: &str = include_str!("../shaders/ops.metal");
const SHADER_METAL3: &str = include_str!("../shaders/gemm_metal3.metal");
const SHADER_MPP: &str = include_str!("../shaders/gemm_mpp.metal");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendPath {
    /// Metal 4 / MetalPerformancePrimitives matmul2d FP16 (Apple M5 Neural Accelerators on macOS 26+).
    Metal4Mpp,
    /// Metal 4 / MPP W8A16 mixed-precision matmul2d (half activations x int8 weights).
    Metal4MppW8A16,
    /// Universal Metal 3 simdgroup_matrix fallback (Apple M1-M5, macOS 13+).
    Metal3Simdgroup,
}

impl fmt::Display for BackendPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metal4Mpp => write!(f, "Metal 4 / MPP FP16 (matmul2d)"),
            Self::Metal4MppW8A16 => write!(f, "Metal 4 / MPP W8A16 (int8)"),
            Self::Metal3Simdgroup => write!(f, "Metal 3 (simdgroup_matrix)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantGemvKind {
    Q8_0,
    Q4_0,
    Q4K,
    Q6K,
    Q5_0,
    Q5_1,
    Q5K,
    F16,
    F32,
}

impl QuantGemvKind {
    pub fn from_ggml_type(dtype: GgmlType) -> Option<Self> {
        match dtype {
            GgmlType::Q8_0 => Some(Self::Q8_0),
            GgmlType::Q4_0 => Some(Self::Q4_0),
            GgmlType::Q4K => Some(Self::Q4K),
            GgmlType::Q6K => Some(Self::Q6K),
            GgmlType::Q5_0 => Some(Self::Q5_0),
            GgmlType::Q5_1 => Some(Self::Q5_1),
            GgmlType::Q5K => Some(Self::Q5K),
            GgmlType::F16 => Some(Self::F16),
            GgmlType::F32 => Some(Self::F32),
            _ => None,
        }
    }

    fn code(self) -> i32 {
        match self {
            Self::Q8_0 => 0,
            Self::Q4_0 => 1,
            Self::Q4K => 2,
            Self::Q6K => 3,
            Self::F16 => 4,
            Self::F32 => 5,
            Self::Q5_0 => 6,
            Self::Q5K => 7,
            Self::Q5_1 => 8,
        }
    }

    fn bytes_for_matrix(self, out_dim: u32, in_dim: u32) -> f64 {
        let out = out_dim as f64;
        let inp = in_dim as f64;
        match self {
            Self::Q8_0 => out * (inp / 32.0) * 34.0,
            Self::Q4_0 => out * (inp / 32.0) * 18.0,
            Self::Q4K => out * (inp / 256.0) * 144.0,
            Self::Q6K => out * (inp / 256.0) * 210.0,
            Self::F16 => out * inp * 2.0,
            Self::F32 => out * inp * 4.0,
            Self::Q5_0 => out * (inp / 32.0) * 22.0,
            Self::Q5_1 => out * (inp / 32.0) * 24.0,
            Self::Q5K => out * (inp / 256.0) * 176.0,
        }
    }
}

impl fmt::Display for QuantGemvKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Q8_0 => write!(f, "Q8_0"),
            Self::Q4_0 => write!(f, "Q4_0"),
            Self::Q4K => write!(f, "Q4_K"),
            Self::Q6K => write!(f, "Q6_K"),
            Self::Q5_0 => write!(f, "Q5_0"),
            Self::Q5_1 => write!(f, "Q5_1"),
            Self::Q5K => write!(f, "Q5_K"),
            Self::F16 => write!(f, "F16"),
            Self::F32 => write!(f, "F32"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub recommended_working_set_bytes: u64,
    pub physical_memory_bytes: u64,
    pub has_unified_memory: bool,
    pub supports_metal4: bool,
    pub gpu_family: i32,
}

impl DeviceInfo {
    pub fn preferred_backend(&self) -> BackendPath {
        if self.supports_metal4 {
            BackendPath::Metal4Mpp
        } else {
            BackendPath::Metal3Simdgroup
        }
    }

    pub fn physical_memory_gb(&self) -> f64 {
        self.physical_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn recommended_working_set_gb(&self) -> f64 {
        self.recommended_working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GemmConfig {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub warmup_iters: u32,
    pub bench_iters: u32,
}

#[derive(Debug, Clone)]
pub struct GemmBenchReport {
    pub backend: BackendPath,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub avg_gpu_ms: f64,
    pub avg_wall_ms: f64,
    pub gpu_tflops: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantGemvConfig {
    pub out_dim: u32,
    pub in_dim: u32,
    pub w_byte_offset: usize,
    pub warmup_iters: u32,
    pub bench_iters: u32,
}

#[derive(Debug, Clone)]
pub struct GemvBenchReport {
    pub kind: QuantGemvKind,
    pub out_dim: u32,
    pub in_dim: u32,
    pub avg_gpu_ms: f64,
    pub effective_gb_s: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct RmsNormConfig {
    pub n_rows: u32,
    pub dim: u32,
    pub eps: f32,
    pub w_byte_offset: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct GqaConfig {
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub seq_len: u32,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct BatchTiming {
    pub gpu_ms: f64,
    pub wall_ms: f64,
}

#[cfg(target_os = "macos")]
mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct RotonMetalCtx {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct RotonMetalBuf {
        _private: [u8; 0],
    }

    #[repr(C)]
    pub struct RotonDeviceInfo {
        pub name: [std::ffi::c_char; 128],
        pub recommended_working_set_bytes: u64,
        pub physical_memory_bytes: u64,
        pub has_unified_memory: i32,
        pub supports_metal4: i32,
        pub gpu_family: i32,
    }

    #[repr(C)]
    pub struct RotonTimingResult {
        pub ok: i32,
        pub avg_gpu_ms: f64,
        pub avg_wall_ms: f64,
        pub error_msg: [std::ffi::c_char; 256],
    }

    unsafe extern "C" {
        pub fn roton_metal_probe(out: *mut RotonDeviceInfo) -> i32;
        pub fn roton_ctx_create(
            ops_msl: *const std::ffi::c_char,
            gemm_m3_msl: *const std::ffi::c_char,
            gemm_mpp_msl: *const std::ffi::c_char,
            err_out: *mut std::ffi::c_char,
            err_cap: usize,
        ) -> *mut RotonMetalCtx;
        pub fn roton_ctx_destroy(ctx: *mut RotonMetalCtx);

        pub fn roton_batch_begin(ctx: *mut RotonMetalCtx) -> i32;
        pub fn roton_batch_commit_wait(ctx: *mut RotonMetalCtx, out: *mut RotonTimingResult);

        pub fn roton_buf_alloc(ctx: *mut RotonMetalCtx, len: usize) -> *mut RotonMetalBuf;
        pub fn roton_buf_wrap_nocopy(
            ctx: *mut RotonMetalCtx,
            page_aligned_ptr: *mut c_void,
            page_aligned_len: usize,
        ) -> *mut RotonMetalBuf;
        pub fn roton_buf_contents(b: *mut RotonMetalBuf) -> *mut c_void;
        pub fn roton_buf_destroy(b: *mut RotonMetalBuf);

        pub fn roton_has_mpp(ctx: *mut RotonMetalCtx) -> i32;
        pub fn roton_op_prefill_pack(
            ctx: *mut RotonMetalCtx,
            kind: u32,
            w: *mut RotonMetalBuf,
            w_offset: usize,
            x: *mut RotonMetalBuf,
            a: *mut RotonMetalBuf,
            b: *mut RotonMetalBuf,
            m: u32,
            n: u32,
            k: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_prefill_attention(
            ctx: *mut RotonMetalCtx,
            q: *mut RotonMetalBuf,
            k: *mut RotonMetalBuf,
            v: *mut RotonMetalBuf,
            kc: *mut RotonMetalBuf,
            vc: *mut RotonMetalBuf,
            y: *mut RotonMetalBuf,
            rows: u32,
            pos: u32,
            heads: u32,
            kv_heads: u32,
            hd: u32,
            theta: f32,
            neox: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_gemm(
            ctx: *mut RotonMetalCtx,
            mode: i32,
            a: *mut RotonMetalBuf,
            b: *mut RotonMetalBuf,
            c: *mut RotonMetalBuf,
            m: u32,
            n: u32,
            k: u32,
            warmup: u32,
            iters: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_rmsnorm(
            ctx: *mut RotonMetalCtx,
            x: *mut RotonMetalBuf,
            w: *mut RotonMetalBuf,
            w_offset: usize,
            y: *mut RotonMetalBuf,
            n_rows: u32,
            dim: u32,
            eps: f32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_rmsnorm_heads(
            ctx: *mut RotonMetalCtx,
            x: *mut RotonMetalBuf,
            w: *mut RotonMetalBuf,
            w_offset: usize,
            n_heads: u32,
            head_dim: u32,
            eps: f32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_rope(
            ctx: *mut RotonMetalCtx,
            x: *mut RotonMetalBuf,
            n_heads: u32,
            head_dim: u32,
            pos: u32,
            theta: f32,
            neox: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_swiglu(
            ctx: *mut RotonMetalCtx,
            gate: *mut RotonMetalBuf,
            up: *mut RotonMetalBuf,
            y: *mut RotonMetalBuf,
            n: u32,
            clamp_limit: f32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_add_residual(
            ctx: *mut RotonMetalCtx,
            dst: *mut RotonMetalBuf,
            src: *mut RotonMetalBuf,
            n: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_add_bias(
            ctx: *mut RotonMetalCtx,
            x: *mut RotonMetalBuf,
            bias: *mut RotonMetalBuf,
            bias_offset: usize,
            n: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_add_bias_rows(
            ctx: *mut RotonMetalCtx,
            x: *mut RotonMetalBuf,
            bias: *mut RotonMetalBuf,
            bias_offset: usize,
            total_n: u32,
            bias_dim: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_kv_write(
            ctx: *mut RotonMetalCtx,
            k_in: *mut RotonMetalBuf,
            v_in: *mut RotonMetalBuf,
            k_cache: *mut RotonMetalBuf,
            v_cache: *mut RotonMetalBuf,
            kv_dim: u32,
            pos: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_quant_gemv(
            ctx: *mut RotonMetalCtx,
            quant_kind: i32,
            w: *mut RotonMetalBuf,
            w_byte_offset: usize,
            x: *mut RotonMetalBuf,
            y: *mut RotonMetalBuf,
            out_dim: u32,
            in_dim: u32,
            warmup: u32,
            iters: u32,
            out: *mut RotonTimingResult,
        );
        pub fn roton_op_gqa_decode(
            ctx: *mut RotonMetalCtx,
            q: *mut RotonMetalBuf,
            k_cache: *mut RotonMetalBuf,
            v_cache: *mut RotonMetalBuf,
            y: *mut RotonMetalBuf,
            n_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            seq_len: u32,
            scale: f32,
            out: *mut RotonTimingResult,
        );
    }
}

#[cfg(target_os = "macos")]
fn check_timing(raw: &ffi::RotonTimingResult) -> Result<(f64, f64), String> {
    if raw.ok == 0 {
        let msg = unsafe { CStr::from_ptr(raw.error_msg.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Err(msg)
    } else {
        Ok((raw.avg_gpu_ms, raw.avg_wall_ms))
    }
}

#[cfg(target_os = "macos")]
fn empty_timing() -> ffi::RotonTimingResult {
    ffi::RotonTimingResult {
        ok: 0,
        avg_gpu_ms: 0.0,
        avg_wall_ms: 0.0,
        error_msg: [0; 256],
    }
}

#[cfg(target_os = "macos")]
pub fn probe_device() -> Result<DeviceInfo, String> {
    let mut raw = ffi::RotonDeviceInfo {
        name: [0; 128],
        recommended_working_set_bytes: 0,
        physical_memory_bytes: 0,
        has_unified_memory: 0,
        supports_metal4: 0,
        gpu_family: 0,
    };
    let rc = unsafe { ffi::roton_metal_probe(&mut raw) };
    if rc != 0 {
        return Err(format!("Metal device probe failed (code {rc})"));
    }
    let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(DeviceInfo {
        name,
        recommended_working_set_bytes: raw.recommended_working_set_bytes,
        physical_memory_bytes: raw.physical_memory_bytes,
        has_unified_memory: raw.has_unified_memory != 0,
        supports_metal4: raw.supports_metal4 != 0,
        gpu_family: raw.gpu_family,
    })
}

#[cfg(not(target_os = "macos"))]
pub fn probe_device() -> Result<DeviceInfo, String> {
    Err("Metal backend is only available on macOS Apple Silicon".to_string())
}

/// Shared unified-memory Metal buffer (either owned shared allocation or zero-copy mmap view).
#[cfg(target_os = "macos")]
pub struct MetalBuffer {
    raw: *mut ffi::RotonMetalBuf,
    len: usize,
}

#[cfg(target_os = "macos")]
impl MetalBuffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_bytes(&self) -> &[u8] {
        let ptr = unsafe { ffi::roton_buf_contents(self.raw) as *const u8 };
        unsafe { slice::from_raw_parts(ptr, self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        let ptr = unsafe { ffi::roton_buf_contents(self.raw) as *mut u8 };
        unsafe { slice::from_raw_parts_mut(ptr, self.len) }
    }

    pub fn as_f32_slice(&self) -> &[f32] {
        assert_eq!(self.len % 4, 0);
        let ptr = unsafe { ffi::roton_buf_contents(self.raw) as *const f32 };
        unsafe { slice::from_raw_parts(ptr, self.len / 4) }
    }

    pub fn as_f32_slice_mut(&mut self) -> &mut [f32] {
        assert_eq!(self.len % 4, 0);
        let ptr = unsafe { ffi::roton_buf_contents(self.raw) as *mut f32 };
        unsafe { slice::from_raw_parts_mut(ptr, self.len / 4) }
    }

    pub fn copy_from_bytes(&mut self, src: &[u8]) {
        assert!(src.len() <= self.len);
        self.as_bytes_mut()[..src.len()].copy_from_slice(src);
    }

    pub fn copy_from_f32(&mut self, src: &[f32]) {
        let bytes =
            unsafe { slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src)) };
        self.copy_from_bytes(bytes);
    }

    pub fn copy_from_u16(&mut self, src: &[u16]) {
        let bytes =
            unsafe { slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src)) };
        self.copy_from_bytes(bytes);
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalBuffer {
    fn drop(&mut self) {
        unsafe { ffi::roton_buf_destroy(self.raw) };
    }
}

/// Persistent Apple Silicon Metal engine with runtime-compiled cached pipelines.
#[cfg(target_os = "macos")]
pub struct MetalContext {
    raw: *mut ffi::RotonMetalCtx,
    info: DeviceInfo,
}

#[cfg(target_os = "macos")]
impl MetalContext {
    pub fn new() -> Result<Self, String> {
        let info = probe_device()?;
        let c_ops = CString::new(SHADER_OPS).map_err(|e| e.to_string())?;
        let c_m3 = CString::new(SHADER_METAL3).map_err(|e| e.to_string())?;
        let c_mpp = CString::new(SHADER_MPP).map_err(|e| e.to_string())?;
        let mut err_buf = [0 as std::ffi::c_char; 256];

        let raw = unsafe {
            ffi::roton_ctx_create(
                c_ops.as_ptr(),
                c_m3.as_ptr(),
                c_mpp.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if raw.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }
        Ok(Self { raw, info })
    }

    pub fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn batch_begin(&self) -> Result<(), String> {
        let rc = unsafe { ffi::roton_batch_begin(self.raw) };
        if rc != 0 {
            Err(format!("failed to begin Metal command batch (code {rc})"))
        } else {
            Ok(())
        }
    }

    pub fn batch_commit_wait(&self) -> Result<BatchTiming, String> {
        let mut timing = empty_timing();
        unsafe { ffi::roton_batch_commit_wait(self.raw, &mut timing) };
        let (gpu_ms, wall_ms) = check_timing(&timing)?;
        Ok(BatchTiming { gpu_ms, wall_ms })
    }

    pub fn alloc_buffer(&self, bytes: usize) -> Result<MetalBuffer, String> {
        let raw = unsafe { ffi::roton_buf_alloc(self.raw, bytes) };
        if raw.is_null() {
            return Err(format!("Metal buffer allocation failed ({bytes} bytes)"));
        }
        Ok(MetalBuffer { raw, len: bytes })
    }

    /// Wraps a page-aligned read-only memory mapping into a zero-copy `MTLBuffer`.
    ///
    /// # Safety
    /// The caller must ensure `page_aligned_ptr` remains valid and mapped for the
    /// entire lifetime of the returned `MetalBuffer`.
    pub unsafe fn wrap_nocopy_buffer(
        &self,
        page_aligned_ptr: *const u8,
        page_aligned_len: usize,
    ) -> Result<MetalBuffer, String> {
        let raw = unsafe {
            ffi::roton_buf_wrap_nocopy(
                self.raw,
                page_aligned_ptr as *mut std::ffi::c_void,
                page_aligned_len,
            )
        };
        if raw.is_null() {
            return Err("Metal newBufferWithBytesNoCopy failed (check page alignment)".to_string());
        }
        Ok(MetalBuffer {
            raw,
            len: page_aligned_len,
        })
    }

    pub fn gemm(
        &self,
        backend: BackendPath,
        cfg: GemmConfig,
        a: &MetalBuffer,
        b: &MetalBuffer,
        c: &mut MetalBuffer,
    ) -> Result<GemmBenchReport, String> {
        let mode = match backend {
            BackendPath::Metal3Simdgroup => 0,
            BackendPath::Metal4Mpp => 1,
            BackendPath::Metal4MppW8A16 => 2,
        };
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_gemm(
                self.raw,
                mode,
                a.raw,
                b.raw,
                c.raw,
                cfg.m,
                cfg.n,
                cfg.k,
                cfg.warmup_iters,
                cfg.bench_iters,
                &mut timing,
            );
        }
        let (avg_gpu_ms, avg_wall_ms) = check_timing(&timing)?;
        let flops = 2.0 * (cfg.m as f64) * (cfg.n as f64) * (cfg.k as f64);
        let gpu_tflops = if avg_gpu_ms > 0.0 {
            flops / (avg_gpu_ms * 1e-3) / 1e12
        } else {
            0.0
        };
        Ok(GemmBenchReport {
            backend,
            m: cfg.m,
            n: cfg.n,
            k: cfg.k,
            avg_gpu_ms,
            avg_wall_ms,
            gpu_tflops,
        })
    }

    pub fn rmsnorm(
        &self,
        x: &MetalBuffer,
        w: &MetalBuffer,
        y: &mut MetalBuffer,
        n_rows: u32,
        dim: u32,
        eps: f32,
    ) -> Result<(), String> {
        self.rmsnorm_with_config(
            x,
            w,
            y,
            RmsNormConfig {
                n_rows,
                dim,
                eps,
                w_byte_offset: 0,
            },
        )
    }

    pub fn rmsnorm_with_config(
        &self,
        x: &MetalBuffer,
        w: &MetalBuffer,
        y: &mut MetalBuffer,
        cfg: RmsNormConfig,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_rmsnorm(
                self.raw,
                x.raw,
                w.raw,
                cfg.w_byte_offset,
                y.raw,
                cfg.n_rows,
                cfg.dim,
                cfg.eps,
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn rmsnorm_heads(
        &self,
        x: &mut MetalBuffer,
        w: &MetalBuffer,
        w_offset: usize,
        n_heads: u32,
        head_dim: u32,
        eps: f32,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_rmsnorm_heads(
                self.raw,
                x.raw,
                w.raw,
                w_offset,
                n_heads,
                head_dim,
                eps,
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn rope(
        &self,
        x: &mut MetalBuffer,
        n_heads: u32,
        head_dim: u32,
        pos: u32,
        theta: f32,
        neox: bool,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_rope(
                self.raw,
                x.raw,
                n_heads,
                head_dim,
                pos,
                theta,
                u32::from(neox),
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn swiglu(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        y: &mut MetalBuffer,
        n: u32,
        clamp_limit: f32,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_swiglu(
                self.raw,
                gate.raw,
                up.raw,
                y.raw,
                n,
                clamp_limit,
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn add_residual(
        &self,
        dst: &mut MetalBuffer,
        src: &MetalBuffer,
        n: u32,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_add_residual(self.raw, dst.raw, src.raw, n, &mut timing);
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn add_bias(
        &self,
        x: &mut MetalBuffer,
        bias: &MetalBuffer,
        bias_offset: usize,
        n: u32,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_add_bias(self.raw, x.raw, bias.raw, bias_offset, n, &mut timing);
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn add_bias_rows(
        &self,
        x: &mut MetalBuffer,
        bias: &MetalBuffer,
        bias_offset: usize,
        total_n: u32,
        bias_dim: u32,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_add_bias_rows(
                self.raw,
                x.raw,
                bias.raw,
                bias_offset,
                total_n,
                bias_dim,
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn kv_write(
        &self,
        k_in: &MetalBuffer,
        v_in: &MetalBuffer,
        k_cache: &mut MetalBuffer,
        v_cache: &mut MetalBuffer,
        kv_dim: u32,
        pos: u32,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_kv_write(
                self.raw,
                k_in.raw,
                v_in.raw,
                k_cache.raw,
                v_cache.raw,
                kv_dim,
                pos,
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }

    pub fn quant_gemv(
        &self,
        kind: QuantGemvKind,
        cfg: QuantGemvConfig,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &mut MetalBuffer,
    ) -> Result<GemvBenchReport, String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_quant_gemv(
                self.raw,
                kind.code(),
                w.raw,
                cfg.w_byte_offset,
                x.raw,
                y.raw,
                cfg.out_dim,
                cfg.in_dim,
                cfg.warmup_iters,
                cfg.bench_iters,
                &mut timing,
            );
        }
        let (avg_gpu_ms, _) = check_timing(&timing)?;
        let bytes_moved = kind.bytes_for_matrix(cfg.out_dim, cfg.in_dim)
            + (cfg.in_dim as f64 + cfg.out_dim as f64) * 4.0;
        let effective_gb_s = if avg_gpu_ms > 0.0 {
            bytes_moved / (avg_gpu_ms * 1e-3) / 1e9
        } else {
            0.0
        };
        Ok(GemvBenchReport {
            kind,
            out_dim: cfg.out_dim,
            in_dim: cfg.in_dim,
            avg_gpu_ms,
            effective_gb_s,
        })
    }

    pub fn gqa_decode(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        y: &mut MetalBuffer,
        cfg: GqaConfig,
    ) -> Result<(), String> {
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_gqa_decode(
                self.raw,
                q.raw,
                k_cache.raw,
                v_cache.raw,
                y.raw,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.head_dim,
                cfg.seq_len,
                cfg.scale,
                &mut timing,
            );
        }
        check_timing(&timing).map(|_| ())
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalContext {
    fn drop(&mut self) {
        unsafe { ffi::roton_ctx_destroy(self.raw) };
    }
}

/// Convenience one-shot FP16 GEMM wrapper.
#[cfg(target_os = "macos")]
pub fn run_gemm_f16(
    backend: BackendPath,
    cfg: GemmConfig,
    a_f16: &[u16],
    b_f16: &[u16],
    c_f32: &mut [f32],
) -> Result<GemmBenchReport, String> {
    let ctx = MetalContext::new()?;
    let mut ba = ctx.alloc_buffer(std::mem::size_of_val(a_f16))?;
    let mut bb = ctx.alloc_buffer(std::mem::size_of_val(b_f16))?;
    let mut bc = ctx.alloc_buffer(std::mem::size_of_val(c_f32))?;
    ba.copy_from_u16(a_f16);
    bb.copy_from_u16(b_f16);
    let rep = ctx.gemm(backend, cfg, &ba, &bb, &mut bc)?;
    c_f32.copy_from_slice(bc.as_f32_slice());
    Ok(rep)
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests {
    use super::*;
    use roton_core::mmap::MmapFile;
    use roton_core::quant::{
        Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, f16_to_f32, f32_to_f16, q4_0_gemv_cpu, q4_k_gemv_cpu,
        q6_k_gemv_cpu, q8_0_gemv_cpu, quantize_q4_0, quantize_q8_0,
    };
    use std::io::Write;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn metal3_mpp_f16_and_w8a16_match_cpu() {
        let ctx = MetalContext::new().expect("MetalContext");
        let (m, n, k) = (96usize, 80usize, 128usize);
        let cfg = GemmConfig {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            warmup_iters: 1,
            bench_iters: 1,
        };
        let a: Vec<u16> = (0..m * k)
            .map(|i| f32_to_f16(((i % 19) as f32 - 9.0) * 0.05))
            .collect();
        let b_f16: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16(((i % 17) as f32 - 8.0) * 0.05))
            .collect();

        let mut expected_f16 = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += f16_to_f32(a[i * k + kk]) * f16_to_f32(b_f16[kk * n + j]);
                }
                expected_f16[i * n + j] = acc;
            }
        }

        let mut ba = ctx.alloc_buffer(a.len() * 2).unwrap();
        let mut bb = ctx.alloc_buffer(b_f16.len() * 2).unwrap();
        let mut bc = ctx.alloc_buffer(m * n * 4).unwrap();
        ba.copy_from_u16(&a);
        bb.copy_from_u16(&b_f16);

        ctx.gemm(BackendPath::Metal3Simdgroup, cfg, &ba, &bb, &mut bc)
            .expect("Metal 3 GEMM");
        assert!(max_abs_diff(bc.as_f32_slice(), &expected_f16) < 1e-2);

        if ctx.device_info().supports_metal4 {
            ctx.gemm(BackendPath::Metal4Mpp, cfg, &ba, &bb, &mut bc)
                .expect("Metal 4 MPP FP16 GEMM");
            assert!(max_abs_diff(bc.as_f32_slice(), &expected_f16) < 1e-2);

            let b_i8: Vec<i8> = (0..k * n).map(|i| ((i % 25) as i8) - 12).collect();
            let mut expected_i8 = vec![0.0f32; m * n];
            for i in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f32;
                    for kk in 0..k {
                        acc += f16_to_f32(a[i * k + kk]) * (b_i8[kk * n + j] as f32);
                    }
                    expected_i8[i * n + j] = acc;
                }
            }
            let mut bb_i8 = ctx.alloc_buffer(b_i8.len()).unwrap();
            let b_u8: Vec<u8> = b_i8.iter().map(|&v| v as u8).collect();
            bb_i8.copy_from_bytes(&b_u8);
            ctx.gemm(BackendPath::Metal4MppW8A16, cfg, &ba, &bb_i8, &mut bc)
                .expect("Metal 4 MPP W8A16 GEMM");
            let err = max_abs_diff(bc.as_f32_slice(), &expected_i8);
            assert!(err < 1e-2, "W8A16 max_abs_err too large: {err}");
        }
    }

    #[test]
    fn core_llm_ops_and_zerocopy_mmap_quant_gemv_match_cpu() {
        let ctx = MetalContext::new().expect("MetalContext");

        // 1. RMSNorm (including non-zero byte offset into weight buffer)
        let dim = 256usize;
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32) - 128.0) * 0.015).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let eps = 1e-5f32;
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (dim as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        let expected_rms: Vec<f32> = x.iter().zip(&w).map(|(xi, wi)| xi * inv * wi).collect();

        let mut bx = ctx.alloc_buffer(dim * 4).unwrap();
        let mut bw = ctx.alloc_buffer(dim * 8).unwrap();
        let mut by = ctx.alloc_buffer(dim * 4).unwrap();
        bx.copy_from_f32(&x);
        bw.as_f32_slice_mut()[dim..2 * dim].copy_from_slice(&w);
        ctx.rmsnorm_with_config(
            &bx,
            &bw,
            &mut by,
            RmsNormConfig {
                n_rows: 1,
                dim: dim as u32,
                eps,
                w_byte_offset: dim * 4,
            },
        )
        .unwrap();
        assert!(max_abs_diff(by.as_f32_slice(), &expected_rms) < 1e-5);

        // 2. Clamped SwiGLU (GLM-5.3-Flash style)
        let gate: Vec<f32> = (0..dim).map(|i| ((i as f32) - 100.0) * 0.1).collect();
        let up: Vec<f32> = (0..dim).map(|i| ((i as f32) - 120.0) * 0.1).collect();
        let limit = 7.0f32;
        let expected_swiglu: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let gc = g.min(limit);
                let uc = u.clamp(-limit, limit);
                (gc / (1.0 + (-gc).exp())) * uc
            })
            .collect();
        let mut bw_single = ctx.alloc_buffer(dim * 4).unwrap();
        bx.copy_from_f32(&gate);
        bw_single.copy_from_f32(&up);
        ctx.swiglu(&bx, &bw_single, &mut by, dim as u32, limit)
            .unwrap();
        assert!(max_abs_diff(by.as_f32_slice(), &expected_swiglu) < 1e-5);

        // 3. RoPE (NeoX mode)
        let (n_heads, head_dim, pos, theta) = (4usize, 64usize, 7u32, 10000.0f32);
        let rope_in: Vec<f32> = (0..n_heads * head_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.1)
            .collect();
        let mut expected_rope = rope_in.clone();
        let half = head_dim / 2;
        for h in 0..n_heads {
            for j in 0..half {
                let freq = theta.powf(-2.0 * (j as f32) / (head_dim as f32));
                let ang = (pos as f32) * freq;
                let (c, s) = (ang.cos(), ang.sin());
                let v0 = expected_rope[h * head_dim + j];
                let v1 = expected_rope[h * head_dim + j + half];
                expected_rope[h * head_dim + j] = v0 * c - v1 * s;
                expected_rope[h * head_dim + j + half] = v0 * s + v1 * c;
            }
        }
        let mut brope = ctx.alloc_buffer(rope_in.len() * 4).unwrap();
        brope.copy_from_f32(&rope_in);
        ctx.rope(
            &mut brope,
            n_heads as u32,
            head_dim as u32,
            pos,
            theta,
            true,
        )
        .unwrap();
        assert!(max_abs_diff(brope.as_f32_slice(), &expected_rope) < 1e-5);

        // 4. Q8_0 & Q4_0 GEMV directly from ZERO-COPY MMAP Metal buffer!
        let (out_dim, in_dim) = (64usize, 256usize);
        let w_f32: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.04)
            .collect();
        let w_q8 = quantize_q8_0(&w_f32);
        let w_q4 = quantize_q4_0(&w_f32);
        let expected_q8 = q8_0_gemv_cpu(&w_q8, &x, out_dim, in_dim);
        let expected_q4 = q4_0_gemv_cpu(&w_q4, &x, out_dim, in_dim);

        let path = std::env::temp_dir().join(format!("roton_zc_gemv_{}.bin", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&w_q8).unwrap();
            f.write_all(&w_q4).unwrap();
        }
        let mmap = MmapFile::open(&path).unwrap();
        let zc_buf = unsafe { ctx.wrap_nocopy_buffer(mmap.as_ptr(), mmap.page_aligned_len()) }
            .expect("zero-copy mmap MetalBuffer");

        bx.copy_from_f32(&x);
        let mut by_gemv = ctx.alloc_buffer(out_dim * 4).unwrap();
        ctx.quant_gemv(
            QuantGemvKind::Q8_0,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 0,
                bench_iters: 1,
            },
            &zc_buf,
            &bx,
            &mut by_gemv,
        )
        .unwrap();
        assert!(max_abs_diff(by_gemv.as_f32_slice(), &expected_q8) < 1e-4);

        ctx.quant_gemv(
            QuantGemvKind::Q4_0,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: w_q8.len(),
                warmup_iters: 0,
                bench_iters: 1,
            },
            &zc_buf,
            &bx,
            &mut by_gemv,
        )
        .unwrap();
        assert!(max_abs_diff(by_gemv.as_f32_slice(), &expected_q4) < 1e-4);
        drop(zc_buf);
        drop(mmap);
        let _ = std::fs::remove_file(&path);

        // 5. GQA Decode Attention (4 query heads, 2 KV heads, seq_len=9)
        let (n_h, n_kv, hd, seq) = (4usize, 2usize, 64usize, 9usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..n_h * hd)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let kc: Vec<f32> = (0..seq * n_kv * hd)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let vc: Vec<f32> = (0..seq * n_kv * hd)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
            .collect();

        let mut expected_attn = vec![0.0f32; n_h * hd];
        let grp = n_h / n_kv;
        for h in 0..n_h {
            let kvh = h / grp;
            let mut scores = vec![0.0f32; seq];
            let mut m = f32::NEG_INFINITY;
            for (t, sc) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[h * hd + d] * kc[(t * n_kv + kvh) * hd + d];
                }
                *sc = dot * scale;
                m = m.max(*sc);
            }
            let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let denom: f32 = exps.iter().sum();
            for (t, &w_t) in exps.iter().enumerate() {
                let p = w_t / denom;
                for d in 0..hd {
                    expected_attn[h * hd + d] += p * vc[(t * n_kv + kvh) * hd + d];
                }
            }
        }

        let mut bq = ctx.alloc_buffer(q.len() * 4).unwrap();
        let mut bk = ctx.alloc_buffer(kc.len() * 4).unwrap();
        let mut bv = ctx.alloc_buffer(vc.len() * 4).unwrap();
        let mut ba = ctx.alloc_buffer(n_h * hd * 4).unwrap();
        bq.copy_from_f32(&q);
        bk.copy_from_f32(&kc);
        bv.copy_from_f32(&vc);
        ctx.gqa_decode(
            &bq,
            &bk,
            &bv,
            &mut ba,
            GqaConfig {
                n_heads: n_h as u32,
                n_kv_heads: n_kv as u32,
                head_dim: hd as u32,
                seq_len: seq as u32,
                scale,
            },
        )
        .unwrap();
        assert!(max_abs_diff(ba.as_f32_slice(), &expected_attn) < 1e-5);
    }

    #[test]
    fn q5_gemv_matches_external_reference() {
        let ctx = MetalContext::new().expect("MetalContext");
        for (kind, block, packed, reference) in [
            (
                QuantGemvKind::Q5_0,
                32,
                include_bytes!("../../roton-core/tests/fixtures/q5_0.bin").as_slice(),
                include_bytes!("../../roton-core/tests/fixtures/q5_0.f32le").as_slice(),
            ),
            (
                QuantGemvKind::Q5_1,
                32,
                include_bytes!("../../roton-core/tests/fixtures/q5_1.bin").as_slice(),
                include_bytes!("../../roton-core/tests/fixtures/q5_1.f32le").as_slice(),
            ),
            (
                QuantGemvKind::Q5K,
                256,
                include_bytes!("../../roton-core/tests/fixtures/q5_k.bin").as_slice(),
                include_bytes!("../../roton-core/tests/fixtures/q5_k.f32le").as_slice(),
            ),
        ] {
            let reference: Vec<f32> = reference
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            let bytes_per_block = packed.len() / 15;
            // Row tails, block-loop boundaries and a GGUF-style nonzero offset.
            for (rows, blocks, offset) in [(1, 1, 0), (3, 2, 32), (5, 3, 256), (7, 33, 32)] {
                let cols = blocks * block;
                let x: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) / 32.0).collect();
                let mut w = vec![0xa5; offset];
                let mut expected = vec![0.0f64; rows];
                for (r, dst) in expected.iter_mut().enumerate() {
                    for b in 0..blocks {
                        let source = (r * blocks + b) % 15;
                        w.extend_from_slice(
                            &packed[source * bytes_per_block..(source + 1) * bytes_per_block],
                        );
                        for j in 0..block {
                            *dst += reference[source * block + j] as f64 * x[b * block + j] as f64;
                        }
                    }
                }
                let mut bw = ctx.alloc_buffer(w.len()).unwrap();
                let mut bx = ctx.alloc_buffer(cols * 4).unwrap();
                let mut by = ctx.alloc_buffer((rows + 1) * 4).unwrap();
                bw.copy_from_bytes(&w);
                bx.copy_from_f32(&x);
                let config = QuantGemvConfig {
                    out_dim: rows as u32,
                    in_dim: cols as u32,
                    w_byte_offset: offset,
                    warmup_iters: 0,
                    bench_iters: 1,
                };
                for batched in [false, true] {
                    by.copy_from_f32(&vec![12345.0; rows + 1]);
                    if batched {
                        ctx.batch_begin().unwrap();
                    }
                    ctx.quant_gemv(kind, config, &bw, &bx, &mut by).unwrap();
                    if batched {
                        ctx.batch_commit_wait().unwrap();
                    }
                    for (r, &want) in expected.iter().enumerate() {
                        let got = by.as_f32_slice()[r] as f64;
                        assert!(
                            (got - want).abs() <= 1e-4 + 1e-5 * want.abs(),
                            "{kind} {rows}x{cols} row {r}: {got} vs {want}"
                        );
                    }
                    assert_eq!(by.as_f32_slice()[rows], 12345.0);
                }
            }
        }
    }

    #[test]
    fn q4k_q6k_f16_f32_gemv_match_cpu() {
        let ctx = MetalContext::new().expect("MetalContext");
        let (out_dim, in_dim) = (36usize, 512usize); // 2 super-blocks per row, non-multiple-of-4-friendly check
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03)
            .collect();
        let mut bx = ctx.alloc_buffer(in_dim * 4).unwrap();
        let mut by = ctx.alloc_buffer(out_dim * 4).unwrap();
        bx.copy_from_f32(&x);

        // 1. Q4_K: synthesize valid GGML Q4_K super-blocks with realistic d, dmin, packed scales & nibbles
        let nb = in_dim / 256;
        let mut w_q4k = vec![0u8; out_dim * nb * Q4_K_BLOCK_BYTES];
        for row in 0..out_dim {
            for b in 0..nb {
                let off = (row * nb + b) * Q4_K_BLOCK_BYTES;
                let d = f32_to_f16(0.015 + ((row + b) % 5) as f32 * 0.004);
                let dmin = f32_to_f16(0.008 + ((row * 3 + b) % 4) as f32 * 0.003);
                w_q4k[off..off + 2].copy_from_slice(&d.to_le_bytes());
                w_q4k[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                for j in 0..12 {
                    w_q4k[off + 4 + j] = ((row * 13 + b * 7 + j * 19) % 251) as u8;
                }
                for j in 0..128 {
                    w_q4k[off + 16 + j] = ((row * 29 + b * 11 + j * 37) % 256) as u8;
                }
            }
        }
        let expected_q4k = q4_k_gemv_cpu(&w_q4k, &x, out_dim, in_dim);
        let mut bw_q4k = ctx.alloc_buffer(w_q4k.len()).unwrap();
        bw_q4k.copy_from_bytes(&w_q4k);
        ctx.quant_gemv(
            QuantGemvKind::Q4K,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 0,
                bench_iters: 1,
            },
            &bw_q4k,
            &bx,
            &mut by,
        )
        .unwrap();
        let err_q4k = max_abs_diff(by.as_f32_slice(), &expected_q4k);
        assert!(err_q4k < 1e-4, "Q4_K GEMV max_abs_err={err_q4k}");

        // 2. Q6_K: synthesize valid GGML Q6_K super-blocks (ql[128], qh[64], scales[16], d:f16)
        let mut w_q6k = vec![0u8; out_dim * nb * Q6_K_BLOCK_BYTES];
        for row in 0..out_dim {
            for b in 0..nb {
                let off = (row * nb + b) * Q6_K_BLOCK_BYTES;
                for j in 0..128 {
                    w_q6k[off + j] = ((row * 17 + b * 5 + j * 41) % 256) as u8;
                }
                for j in 0..64 {
                    w_q6k[off + 128 + j] = ((row * 23 + b * 13 + j * 53) % 256) as u8;
                }
                for j in 0..16 {
                    let sc = (((row * 7 + b * 3 + j * 11) % 25) as i8) - 12;
                    w_q6k[off + 192 + j] = sc as u8;
                }
                let d = f32_to_f16(0.012 + ((row + b * 2) % 6) as f32 * 0.003);
                w_q6k[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
            }
        }
        let expected_q6k = q6_k_gemv_cpu(&w_q6k, &x, out_dim, in_dim);
        let mut bw_q6k = ctx.alloc_buffer(w_q6k.len()).unwrap();
        bw_q6k.copy_from_bytes(&w_q6k);
        ctx.quant_gemv(
            QuantGemvKind::Q6K,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 0,
                bench_iters: 1,
            },
            &bw_q6k,
            &bx,
            &mut by,
        )
        .unwrap();
        let err_q6k = max_abs_diff(by.as_f32_slice(), &expected_q6k);
        assert!(err_q6k < 1e-4, "Q6_K GEMV max_abs_err={err_q6k}");

        // 3. F16 GEMV
        let w_f16: Vec<u16> = (0..out_dim * in_dim)
            .map(|i| f32_to_f16(((i % 31) as f32 - 15.0) * 0.02))
            .collect();
        let mut expected_f16 = vec![0.0f32; out_dim];
        for (r, dst) in expected_f16.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for c in 0..in_dim {
                acc += f16_to_f32(w_f16[r * in_dim + c]) * x[c];
            }
            *dst = acc;
        }
        let mut bw_f16 = ctx.alloc_buffer(w_f16.len() * 2).unwrap();
        bw_f16.copy_from_u16(&w_f16);
        ctx.quant_gemv(
            QuantGemvKind::F16,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 0,
                bench_iters: 1,
            },
            &bw_f16,
            &bx,
            &mut by,
        )
        .unwrap();
        let err_f16 = max_abs_diff(by.as_f32_slice(), &expected_f16);
        assert!(err_f16 < 1e-4, "F16 GEMV max_abs_err={err_f16}");

        // 4. F32 GEMV
        let w_f32: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.025)
            .collect();
        let mut expected_f32 = vec![0.0f32; out_dim];
        for (r, dst) in expected_f32.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for c in 0..in_dim {
                acc += w_f32[r * in_dim + c] * x[c];
            }
            *dst = acc;
        }
        let mut bw_f32 = ctx.alloc_buffer(w_f32.len() * 4).unwrap();
        bw_f32.copy_from_f32(&w_f32);
        ctx.quant_gemv(
            QuantGemvKind::F32,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 0,
                bench_iters: 1,
            },
            &bw_f32,
            &bx,
            &mut by,
        )
        .unwrap();
        let err_f32 = max_abs_diff(by.as_f32_slice(), &expected_f32);
        assert!(err_f32 < 1e-4, "F32 GEMV max_abs_err={err_f32}");
    }

    #[test]
    fn bias_qknorm_kv_write_and_single_batch_match_cpu() {
        let ctx = MetalContext::new().expect("MetalContext");

        // Setup: 4 heads x 64 head_dim = 256 elements, fused inside one Metal command batch!
        let (n_heads, head_dim) = (4usize, 64usize);
        let kv_dim = n_heads * head_dim;
        let max_seq = 8usize;
        let pos = 3usize;
        let eps = 1e-6f32;

        let k_init: Vec<f32> = (0..kv_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let v_init: Vec<f32> = (0..kv_dim)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        let bias_k: Vec<f32> = (0..kv_dim).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let qk_weight: Vec<f32> = (0..head_dim).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();

        // CPU reference: k = rmsnorm_heads(k_init + bias_k), then write (k, v_init) into cache[pos]
        let mut expected_k: Vec<f32> = k_init.iter().zip(&bias_k).map(|(a, b)| a + b).collect();
        for h in 0..n_heads {
            let slice = &mut expected_k[h * head_dim..(h + 1) * head_dim];
            let mean_sq = slice.iter().map(|v| v * v).sum::<f32>() / (head_dim as f32);
            let inv = 1.0 / (mean_sq + eps).sqrt();
            for (v, &w) in slice.iter_mut().zip(&qk_weight) {
                *v = *v * inv * w;
            }
        }

        let mut bk = ctx.alloc_buffer(kv_dim * 4).unwrap();
        let mut bv = ctx.alloc_buffer(kv_dim * 4).unwrap();
        // Pack bias and qk_weight at non-zero byte offsets to test offset forwarding
        let mut b_params = ctx.alloc_buffer((kv_dim + head_dim) * 4).unwrap();
        b_params.as_f32_slice_mut()[..kv_dim].copy_from_slice(&bias_k);
        b_params.as_f32_slice_mut()[kv_dim..].copy_from_slice(&qk_weight);

        let mut k_cache = ctx.alloc_buffer(max_seq * kv_dim * 4).unwrap();
        let mut v_cache = ctx.alloc_buffer(max_seq * kv_dim * 4).unwrap();
        bk.copy_from_f32(&k_init);
        bv.copy_from_f32(&v_init);

        // Execute add_bias -> rmsnorm_heads -> kv_write inside ONE command buffer batch
        ctx.batch_begin().unwrap();
        ctx.add_bias(&mut bk, &b_params, 0, kv_dim as u32).unwrap();
        ctx.rmsnorm_heads(
            &mut bk,
            &b_params,
            kv_dim * 4,
            n_heads as u32,
            head_dim as u32,
            eps,
        )
        .unwrap();
        ctx.kv_write(
            &bk,
            &bv,
            &mut k_cache,
            &mut v_cache,
            kv_dim as u32,
            pos as u32,
        )
        .unwrap();
        let timing = ctx.batch_commit_wait().unwrap();
        assert!(timing.gpu_ms >= 0.0);

        let slot = pos * kv_dim..(pos + 1) * kv_dim;
        let err_k = max_abs_diff(&k_cache.as_f32_slice()[slot.clone()], &expected_k);
        let err_v = max_abs_diff(&v_cache.as_f32_slice()[slot], &v_init);
        assert!(err_k < 1e-5, "batched bias+qknorm+kv_write K err={err_k}");
        assert!(err_v < 1e-6, "batched kv_write V err={err_v}");
    }
}
