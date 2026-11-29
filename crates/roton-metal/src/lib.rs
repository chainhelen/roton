use std::ffi::{CStr, CString};
use std::fmt;

const SHADER_METAL3: &str = include_str!("../shaders/gemm_metal3.metal");
const SHADER_MPP: &str = include_str!("../shaders/gemm_mpp.metal");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendPath {
    /// Metal 4 / MetalPerformancePrimitives matmul2d (Apple M5 Neural Accelerators on macOS 26+).
    Metal4Mpp,
    /// Universal Metal 3 simdgroup_matrix fallback (Apple M1-M5, macOS 13+).
    Metal3Simdgroup,
}

impl fmt::Display for BackendPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Metal4Mpp => write!(f, "Metal 4 / MPP (matmul2d)"),
            Self::Metal3Simdgroup => write!(f, "Metal 3 (simdgroup_matrix)"),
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

#[cfg(target_os = "macos")]
mod ffi {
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
    pub struct RotonGemmResult {
        pub ok: i32,
        pub avg_gpu_ms: f64,
        pub avg_wall_ms: f64,
        pub error_msg: [std::ffi::c_char; 256],
    }

    unsafe extern "C" {
        pub fn roton_metal_probe(out: *mut RotonDeviceInfo) -> i32;
        pub fn roton_metal_run_gemm(
            msl_source: *const std::ffi::c_char,
            fn_name: *const std::ffi::c_char,
            use_msl4: i32,
            tile_m: u32,
            tile_n: u32,
            a_f16: *const u16,
            b_f16: *const u16,
            c_f32: *mut f32,
            m: u32,
            n: u32,
            k: u32,
            warmup_iters: u32,
            bench_iters: u32,
            out: *mut RotonGemmResult,
        );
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

#[cfg(target_os = "macos")]
pub fn run_gemm_f16(
    backend: BackendPath,
    cfg: GemmConfig,
    a_f16: &[u16],
    b_f16: &[u16],
    c_f32: &mut [f32],
) -> Result<GemmBenchReport, String> {
    assert_eq!(a_f16.len(), (cfg.m as usize) * (cfg.k as usize));
    assert_eq!(b_f16.len(), (cfg.k as usize) * (cfg.n as usize));
    assert_eq!(c_f32.len(), (cfg.m as usize) * (cfg.n as usize));

    let (src, fn_name, use_msl4, tile_m, tile_n) = match backend {
        BackendPath::Metal4Mpp => (SHADER_MPP, "gemm_f16_mpp", 1, 64, 32),
        BackendPath::Metal3Simdgroup => (SHADER_METAL3, "gemm_f16_metal3", 0, 32, 32),
    };

    let c_src = CString::new(src).map_err(|e| e.to_string())?;
    let c_fn = CString::new(fn_name).map_err(|e| e.to_string())?;
    let mut raw = ffi::RotonGemmResult {
        ok: 0,
        avg_gpu_ms: 0.0,
        avg_wall_ms: 0.0,
        error_msg: [0; 256],
    };

    unsafe {
        ffi::roton_metal_run_gemm(
            c_src.as_ptr(),
            c_fn.as_ptr(),
            use_msl4,
            tile_m,
            tile_n,
            a_f16.as_ptr(),
            b_f16.as_ptr(),
            c_f32.as_mut_ptr(),
            cfg.m,
            cfg.n,
            cfg.k,
            cfg.warmup_iters,
            cfg.bench_iters,
            &mut raw,
        );
    }

    if raw.ok == 0 {
        let msg = unsafe { CStr::from_ptr(raw.error_msg.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        return Err(msg);
    }

    let flops = 2.0 * (cfg.m as f64) * (cfg.n as f64) * (cfg.k as f64);
    let gpu_tflops = if raw.avg_gpu_ms > 0.0 {
        flops / (raw.avg_gpu_ms * 1e-3) / 1e12
    } else {
        0.0
    };

    Ok(GemmBenchReport {
        backend,
        m: cfg.m,
        n: cfg.n,
        k: cfg.k,
        avg_gpu_ms: raw.avg_gpu_ms,
        avg_wall_ms: raw.avg_wall_ms,
        gpu_tflops,
    })
}

#[cfg(test)]
#[cfg(target_os = "macos")]
mod tests {
    use super::*;
    use roton_core::quant::{f16_to_f32, f32_to_f16};

    fn cpu_gemm_ref(a: &[u16], b: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += f16_to_f32(a[i * k + kk]) * f16_to_f32(b[kk * n + j]);
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    #[test]
    fn metal3_and_metal4_mpp_match_cpu_reference() {
        let info = probe_device().expect("Apple Silicon Metal device");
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
        let b: Vec<u16> = (0..k * n)
            .map(|i| f32_to_f16(((i % 17) as f32 - 8.0) * 0.05))
            .collect();
        let expected = cpu_gemm_ref(&a, &b, m, n, k);

        let mut c3 = vec![0.0f32; m * n];
        run_gemm_f16(BackendPath::Metal3Simdgroup, cfg, &a, &b, &mut c3).expect("Metal 3 GEMM");
        let err3 = c3
            .iter()
            .zip(expected.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(err3 < 1e-2, "Metal 3 max_abs_err too large: {err3}");

        if info.supports_metal4 {
            let mut c4 = vec![0.0f32; m * n];
            run_gemm_f16(BackendPath::Metal4Mpp, cfg, &a, &b, &mut c4).expect("Metal 4 MPP GEMM");
            let err4 = c4
                .iter()
                .zip(expected.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(err4 < 1e-2, "Metal 4 MPP max_abs_err too large: {err4}");
        }
    }
}
