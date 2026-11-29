use std::env;
use std::process::ExitCode;

use roton_core::gguf::GgufFile;
use roton_core::model::{CATALOG, FitStatus, evaluate_fit};
use roton_core::quant::f32_to_f16;
use roton_metal::{BackendPath, GemmConfig, probe_device, run_gemm_f16};

fn print_usage() {
    eprintln!(
        "roton {} — Zero-friction Rust + Metal 4 / MPP inference engine for Apple Silicon\n\n\
         USAGE:\n\
           roton info                  Show Apple Silicon GPU & Metal 4 / MPP capabilities\n\
           roton plan                  Evaluate target MoE models against this Mac's memory\n\
           roton bench [M N K]         Benchmark Metal 3 simdgroup vs Metal 4 MPP matmul2d\n\
           roton inspect <model.gguf>  Inspect GGUF v2/v3 metadata and tensor layout",
        env!("CARGO_PKG_VERSION")
    );
}

fn cmd_info() -> ExitCode {
    match probe_device() {
        Ok(info) => {
            println!("roton {}", env!("CARGO_PKG_VERSION"));
            println!("  GPU Device        : {}", info.name);
            println!("  Apple GPU Family  : Apple{}", info.gpu_family);
            println!(
                "  Unified Memory    : {:.1} GiB (Metal residency cap: {:.1} GiB)",
                info.physical_memory_gb(),
                info.recommended_working_set_gb()
            );
            println!(
                "  Metal 4 / MPP     : {}",
                if info.supports_metal4 {
                    "supported (macOS 26+)"
                } else {
                    "unavailable (Metal 3 fallback)"
                }
            );
            println!("  Selected Backend  : {}", info.preferred_backend());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_plan() -> ExitCode {
    let ram_gb = match probe_device() {
        Ok(info) => info.physical_memory_gb(),
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("Hardware memory budget: {:.1} GiB unified RAM\n", ram_gb);
    println!(
        "{:<18} {:<18} {:<12} {:>8}  STATUS",
        "MODEL", "PARAMS", "QUANT", "SIZE"
    );
    println!("{}", "-".repeat(78));
    for m in CATALOG {
        let status = match evaluate_fit(m, ram_gb) {
            FitStatus::AllInMemory => "ALL-IN-MEMORY (peak tok/s)",
            FitStatus::HybridStreaming => "HYBRID (NVMe / cluster streaming)",
            FitStatus::InsufficientMemory => "NEEDS MORE RAM",
        };
        println!(
            "{:<18} {:<18} {:<12} {:>6.1} GB  {}",
            m.id, m.params_desc, m.quant, m.weight_gb, status
        );
    }
    ExitCode::SUCCESS
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let (m, n, k) = if args.len() == 3 {
        let parse = |s: &str| s.parse::<u32>().ok();
        match (parse(&args[0]), parse(&args[1]), parse(&args[2])) {
            (Some(m), Some(n), Some(k)) if m > 0 && n > 0 && k > 0 => (m, n, k),
            _ => {
                eprintln!("error: expected positive integers M N K");
                return ExitCode::FAILURE;
            }
        }
    } else {
        (2048, 2048, 2048)
    };

    let info = match probe_device() {
        Ok(i) => i,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!(
        "Benchmarking FP16->FP32 GEMM ({m}x{k} * {k}x{n}) on {} (Apple{})...",
        info.name, info.gpu_family
    );

    let cfg = GemmConfig {
        m,
        n,
        k,
        warmup_iters: 3,
        bench_iters: 10,
    };

    let a: Vec<u16> = (0..(m as usize) * (k as usize))
        .map(|i| f32_to_f16(((i % 23) as f32 - 11.0) * 0.02))
        .collect();
    let b: Vec<u16> = (0..(k as usize) * (n as usize))
        .map(|i| f32_to_f16(((i % 29) as f32 - 14.0) * 0.02))
        .collect();

    let mut c3 = vec![0.0f32; (m as usize) * (n as usize)];
    let r3 = match run_gemm_f16(BackendPath::Metal3Simdgroup, cfg, &a, &b, &mut c3) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Metal 3 failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "  {:<28}  gpu={:6.2} ms  wall={:6.2} ms  {:6.2} TFLOPS",
        r3.backend.to_string(),
        r3.avg_gpu_ms,
        r3.avg_wall_ms,
        r3.gpu_tflops
    );

    if info.supports_metal4 {
        let mut c4 = vec![0.0f32; (m as usize) * (n as usize)];
        match run_gemm_f16(BackendPath::Metal4Mpp, cfg, &a, &b, &mut c4) {
            Ok(r4) => {
                let max_diff = c3
                    .iter()
                    .zip(c4.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                let speedup = r3.avg_gpu_ms / r4.avg_gpu_ms.max(1e-9);
                println!(
                    "  {:<28}  gpu={:6.2} ms  wall={:6.2} ms  {:6.2} TFLOPS  ({:.2}x vs Metal 3, max_diff={:.2e})",
                    r4.backend.to_string(),
                    r4.avg_gpu_ms,
                    r4.avg_wall_ms,
                    r4.gpu_tflops,
                    speedup,
                    max_diff
                );
            }
            Err(e) => {
                eprintln!("  Metal 4 / MPP unavailable: {e}");
            }
        }
    }
    ExitCode::SUCCESS
}

fn cmd_inspect(path: &str) -> ExitCode {
    match GgufFile::open(path) {
        Ok(gguf) => {
            println!("GGUF v{} — {}", gguf.version, path);
            println!(
                "  Architecture  : {}",
                gguf.architecture().unwrap_or("<unknown>")
            );
            println!(
                "  Model Name    : {}",
                gguf.model_name().unwrap_or("<unnamed>")
            );
            println!("  Metadata KVs  : {}", gguf.metadata.len());
            println!("  Tensors       : {}", gguf.tensors.len());
            println!(
                "  Data Offset   : {} bytes (align {})",
                gguf.data_offset, gguf.alignment
            );
            println!(
                "  Weight Bytes  : {:.2} GiB",
                gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            for t in gguf.tensors.iter().take(10) {
                println!("    - {:<42} {:?}  {}", t.name, t.dims, t.dtype);
            }
            if gguf.tensors.len() > 10 {
                println!("    ... ({} more tensors)", gguf.tensors.len() - 10);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error reading {path}: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("info") => cmd_info(),
        Some("plan") => cmd_plan(),
        Some("bench") => cmd_bench(&args[1..]),
        Some("inspect") if args.len() == 2 => cmd_inspect(&args[1]),
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}
