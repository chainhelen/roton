mod cluster;
mod json;
mod server;

use std::env;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use roton_core::gguf::GgufFile;
use roton_core::model::{CATALOG, FitStatus, evaluate_fit};
use roton_core::quant::{
    Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, f32_to_f16, quantize_q4_0, quantize_q8_0,
};
use roton_core::sampler::SamplerConfig;
use roton_metal::gguf_runner::{CachedDecodeSession, GenerateOptions, GgufRunner, PrefillOptions};
use roton_metal::{
    BackendPath, GemmConfig, MetalContext, QuantGemvConfig, QuantGemvKind, probe_device,
};
use server::{ServeConfig, run_server};

fn print_usage() {
    eprintln!(
        "roton {} — Rust + Metal LLM inference engine for Apple Silicon\n\n\
         USAGE:\n\
           roton info                  Show Apple Silicon GPU & Metal 4 / MPP capabilities\n\
           roton plan                  Evaluate target MoE models against this Mac's memory\n\
           roton bench [M N K]         Benchmark Prefill (Metal 3 vs Metal 4 MPP) & Decode GEMV\n\
           roton inspect <model.gguf>  Inspect GGUF v2/v3 metadata and tensor layout\n\
           roton cluster --help        Experimental TCP layer workers, run and parity verification\n\
           roton run <model.gguf> <prompt> [--max-tokens N] [--max-ctx N] [--prefill-batch 1..512] [--prefill-backend auto|metal3|mpp]\n\
                                       [--temp T] [--top-p P] [--seed S] [--chat] [--system S]\n\
                                       Run Metal inference (llama / qwen2 / qwen3 dense GGUF)\n\
           roton chat <model.gguf> [--max-tokens N] [--max-ctx N] [--prefill-batch N] [--temp T]\n\
                                       Interactive multi-turn terminal chat\n\
           roton serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--max-ctx 4096] [--prefill-batch 64]\n\
                                       OpenAI (/v1/chat/completions) & Anthropic (/v1/messages) HTTP server",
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

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let info = ctx.device_info();

    println!(
        "[Prefill GEMM] ({m}x{k} * {k}x{n}) on {} (Apple{})",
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

    let mut ba = ctx.alloc_buffer(a.len() * 2).unwrap();
    let mut bb = ctx.alloc_buffer(b.len() * 2).unwrap();
    let mut bc3 = ctx.alloc_buffer((m as usize) * (n as usize) * 4).unwrap();
    ba.copy_from_u16(&a);
    bb.copy_from_u16(&b);

    let r3 = match ctx.gemm(BackendPath::Metal3Simdgroup, cfg, &ba, &bb, &mut bc3) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Metal 3 failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "  {:<30}  gpu={:6.2} ms  {:6.2} TFLOPS",
        r3.backend.to_string(),
        r3.avg_gpu_ms,
        r3.gpu_tflops
    );

    if info.supports_metal4 {
        let mut bc4 = ctx.alloc_buffer((m as usize) * (n as usize) * 4).unwrap();
        if let Ok(r4) = ctx.gemm(BackendPath::Metal4Mpp, cfg, &ba, &bb, &mut bc4) {
            let max_diff = bc3
                .as_f32_slice()
                .iter()
                .zip(bc4.as_f32_slice().iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let speedup = r3.avg_gpu_ms / r4.avg_gpu_ms.max(1e-9);
            println!(
                "  {:<30}  gpu={:6.2} ms  {:6.2} TFLOPS  ({:.2}x vs M3, diff={:.2e})",
                r4.backend.to_string(),
                r4.avg_gpu_ms,
                r4.gpu_tflops,
                speedup,
                max_diff
            );
        }

        let b_i8: Vec<u8> = (0..(k as usize) * (n as usize))
            .map(|i| (((i % 25) as i8) - 12) as u8)
            .collect();
        let mut bb_i8 = ctx.alloc_buffer(b_i8.len()).unwrap();
        bb_i8.copy_from_bytes(&b_i8);
        if let Ok(r8) = ctx.gemm(BackendPath::Metal4MppW8A16, cfg, &ba, &bb_i8, &mut bc4) {
            let speedup = r3.avg_gpu_ms / r8.avg_gpu_ms.max(1e-9);
            println!(
                "  {:<30}  gpu={:6.2} ms  {:6.2} TFLOPS  ({:.2}x vs M3)",
                r8.backend.to_string(),
                r8.avg_gpu_ms,
                r8.gpu_tflops,
                speedup
            );
        }
    }

    // Decode bandwidth benchmark (4096 x 14336 typical MLP projection)
    let (out_dim, in_dim) = (14336usize, 4096usize);
    println!("\n[Decode GEMV Bandwidth] ({out_dim}x{in_dim}, single-token decode)");
    let w_f32: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| ((i % 31) as f32 - 15.0) * 0.03)
        .collect();
    let x_f32: Vec<f32> = (0..in_dim)
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let w_q8 = quantize_q8_0(&w_f32);
    let w_q4 = quantize_q4_0(&w_f32);

    let mut bx = ctx.alloc_buffer(in_dim * 4).unwrap();
    let mut by = ctx.alloc_buffer(out_dim * 4).unwrap();
    bx.copy_from_f32(&x_f32);

    let mut bw8 = ctx.alloc_buffer(w_q8.len()).unwrap();
    bw8.copy_from_bytes(&w_q8);
    let g8 = ctx
        .quant_gemv(
            QuantGemvKind::Q8_0,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 5,
                bench_iters: 20,
            },
            &bw8,
            &bx,
            &mut by,
        )
        .unwrap();
    println!(
        "  {:<30}  gpu={:6.3} ms  {:6.1} GB/s",
        "Q8_0 GEMV (unified memory)", g8.avg_gpu_ms, g8.effective_gb_s
    );

    let mut bw4 = ctx.alloc_buffer(w_q4.len()).unwrap();
    bw4.copy_from_bytes(&w_q4);
    let g4 = ctx
        .quant_gemv(
            QuantGemvKind::Q4_0,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 5,
                bench_iters: 20,
            },
            &bw4,
            &bx,
            &mut by,
        )
        .unwrap();
    println!(
        "  {:<30}  gpu={:6.3} ms  {:6.1} GB/s",
        "Q4_0 GEMV (unified memory)", g4.avg_gpu_ms, g4.effective_gb_s
    );
    let nb = in_dim / 256;
    let w_q4k = vec![0x3Cu8; out_dim * nb * Q4_K_BLOCK_BYTES];
    let mut bw4k = ctx.alloc_buffer(w_q4k.len()).unwrap();
    bw4k.copy_from_bytes(&w_q4k);
    let g4k = ctx
        .quant_gemv(
            QuantGemvKind::Q4K,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 5,
                bench_iters: 20,
            },
            &bw4k,
            &bx,
            &mut by,
        )
        .unwrap();
    println!(
        "  {:<30}  gpu={:6.3} ms  {:6.1} GB/s",
        "Q4_K GEMV (8-lane/block)", g4k.avg_gpu_ms, g4k.effective_gb_s
    );

    let w_q6k = vec![0x3Cu8; out_dim * nb * Q6_K_BLOCK_BYTES];
    let mut bw6k = ctx.alloc_buffer(w_q6k.len()).unwrap();
    bw6k.copy_from_bytes(&w_q6k);
    let g6k = ctx
        .quant_gemv(
            QuantGemvKind::Q6K,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: 0,
                warmup_iters: 5,
                bench_iters: 20,
            },
            &bw6k,
            &bx,
            &mut by,
        )
        .unwrap();
    println!(
        "  {:<30}  gpu={:6.3} ms  {:6.1} GB/s",
        "Q6_K GEMV (8-lane/block)", g6k.avg_gpu_ms, g6k.effective_gb_s
    );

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
            if let Some(cfg) = gguf.transformer_config() {
                println!(
                    "  Layers/Hidden : {} layers × d={} (heads={}/{}, ffn={})",
                    cfg.num_layers,
                    cfg.hidden_size,
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.intermediate_size
                );
                if let (Some(ec), Some(eu)) = (cfg.expert_count, cfg.experts_used) {
                    println!("  MoE Routing   : top-{eu} of {ec} experts");
                }
            }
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

fn cmd_run(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        eprintln!(
            "usage: roton run <model.gguf> <prompt> [--max-tokens N] [--max-ctx N] [--prefill-batch 1..512] [--prefill-backend auto|metal3|mpp]"
        );
        return ExitCode::from(2);
    }
    let model_path = &args[0];
    let mut prompt_parts: Vec<&str> = Vec::new();
    let mut max_tokens: usize = 32;
    let mut max_ctx: usize = 512;
    let mut prefill = PrefillOptions::default();
    let mut sampler = SamplerConfig::greedy();
    let mut use_chat = false;
    let mut system_prompt: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--max-tokens" | "-n" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n > 0 => max_tokens = n,
                    _ => {
                        eprintln!("error: --max-tokens expects a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--max-ctx" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n > 0 => max_ctx = n,
                    _ => {
                        eprintln!("error: --max-ctx expects a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--prefill-batch" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n @ 1..=512) => prefill.batch_size = n,
                    _ => {
                        eprintln!("error: --prefill-batch expects an integer in 1..=512");
                        return ExitCode::from(2);
                    }
                }
            }
            "--prefill-backend" => {
                i += 1;
                prefill.backend = match args.get(i).map(String::as_str) {
                    Some("auto") => None,
                    Some("metal3") => Some(BackendPath::Metal3Simdgroup),
                    Some("mpp") => Some(BackendPath::Metal4Mpp),
                    _ => {
                        eprintln!("error: --prefill-backend expects auto, metal3, or mpp");
                        return ExitCode::from(2);
                    }
                };
            }
            "--temp" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    Some(t) if t >= 0.0 => sampler.temperature = t,
                    _ => {
                        eprintln!("error: --temp expects a non-negative float");
                        return ExitCode::from(2);
                    }
                }
            }
            "--top-p" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    Some(tp) if tp > 0.0 && tp <= 1.0 => sampler.top_p = tp,
                    _ => {
                        eprintln!("error: --top-p expects a float in (0, 1]");
                        return ExitCode::from(2);
                    }
                }
            }
            "--seed" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<u64>().ok()) {
                    Some(sd) => sampler.seed = sd,
                    _ => {
                        eprintln!("error: --seed expects an unsigned integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--chat" => {
                use_chat = true;
            }
            "--system" => {
                i += 1;
                match args.get(i) {
                    Some(sp) => system_prompt = Some(sp.clone()),
                    None => {
                        eprintln!("error: --system expects a string");
                        return ExitCode::from(2);
                    }
                }
            }
            other if other.starts_with("--") => {
                eprintln!("error: unknown option {other}");
                return ExitCode::from(2);
            }
            other => prompt_parts.push(other),
        }
        i += 1;
    }
    let prompt = prompt_parts.join(" ");

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let runner = match GgufRunner::load(&ctx, model_path, max_ctx) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error loading {model_path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    let effective_prompt = if use_chat {
        runner
            .tokenizer
            .format_chat_prompt(system_prompt.as_deref(), &[], &prompt)
    } else {
        prompt
    };

    let mut stdout = io::stdout();
    let res = runner.generate_with_options(
        &ctx,
        &effective_prompt,
        max_tokens,
        prefill,
        sampler,
        |piece| {
            let _ = write!(stdout, "{piece}");
            let _ = stdout.flush();
        },
    );
    println!();

    match res {
        Ok((_ids, stats)) => {
            eprintln!(
                "[roton] prefill: {} tok ({:.1} tok/s) | generated: {} tok | decode: {} steps ({:.1} steps/s)",
                stats.prompt_tokens,
                stats.prefill_tok_s(),
                stats.generated_tokens,
                stats.decode_steps,
                stats.decode_tok_s()
            );
            if let Some(backend) = stats.prefill_backend {
                eprintln!(
                    "[roton] prefill backend: {backend} | batch: {} | scratch: {:.2} MiB | prefill: {:.2} ms",
                    prefill.batch_size,
                    stats.prefill_scratch_bytes as f64 / 1048576.0,
                    stats.prefill_ms
                );
            } else {
                eprintln!(
                    "[roton] prefill backend: sequential GEMV | prefill: {:.2} ms",
                    stats.prefill_ms
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_chat(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!(
            "usage: roton chat <model.gguf> [--max-tokens N] [--max-ctx N] [--prefill-batch 1..512] [--prefill-backend auto|metal3|mpp] [--temp T] [--top-p P] [--system S]"
        );
        return ExitCode::from(2);
    }
    let model_path = &args[0];
    let mut max_tokens: usize = 256;
    let mut max_ctx: usize = 2048;
    let mut prefill = PrefillOptions {
        batch_size: 64,
        backend: None,
    };
    let mut sampler = SamplerConfig {
        temperature: 0.7,
        top_p: 0.9,
        seed: 42,
    };
    let mut system_prompt: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--max-tokens" | "-n" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n > 0 => max_tokens = n,
                    _ => {
                        eprintln!("error: --max-tokens expects a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--max-ctx" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n > 0 => max_ctx = n,
                    _ => {
                        eprintln!("error: --max-ctx expects a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--prefill-batch" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n @ 1..=512) => prefill.batch_size = n,
                    _ => {
                        eprintln!("error: --prefill-batch expects an integer in 1..=512");
                        return ExitCode::from(2);
                    }
                }
            }
            "--prefill-backend" => {
                i += 1;
                prefill.backend = match args.get(i).map(String::as_str) {
                    Some("auto") => None,
                    Some("metal3") => Some(BackendPath::Metal3Simdgroup),
                    Some("mpp") => Some(BackendPath::Metal4Mpp),
                    _ => {
                        eprintln!("error: --prefill-backend expects auto, metal3, or mpp");
                        return ExitCode::from(2);
                    }
                };
            }
            "--temp" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    Some(t) if t >= 0.0 => sampler.temperature = t,
                    _ => {
                        eprintln!("error: --temp expects a non-negative float");
                        return ExitCode::from(2);
                    }
                }
            }
            "--top-p" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    Some(tp) if tp > 0.0 && tp <= 1.0 => sampler.top_p = tp,
                    _ => {
                        eprintln!("error: --top-p expects a float in (0, 1]");
                        return ExitCode::from(2);
                    }
                }
            }
            "--system" => {
                i += 1;
                match args.get(i) {
                    Some(sp) => system_prompt = Some(sp.clone()),
                    None => {
                        eprintln!("error: --system expects a string");
                        return ExitCode::from(2);
                    }
                }
            }
            other => {
                eprintln!("error: unknown option {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let ctx = match MetalContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let runner = match GgufRunner::load(&ctx, model_path, max_ctx) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error loading {model_path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    eprintln!(
        "roton {} chat — {} ({}L × d={}, heads={}/{}, hd={}). Type /exit or /clear.",
        env!("CARGO_PKG_VERSION"),
        model_path,
        runner.cfg.num_layers,
        runner.cfg.hidden_size,
        runner.cfg.num_heads,
        runner.cfg.num_kv_heads,
        runner.cfg.head_dim()
    );

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut session = match CachedDecodeSession::new(&ctx, &runner) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut history: Vec<(String, String)> = Vec::new();
    let mut turn = 0u64;

    loop {
        let _ = write!(
            stdout,
            "
> "
        );
        let _ = stdout.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("input error: {e}");
                return ExitCode::FAILURE;
            }
        }
        let user_msg = line.trim();
        if user_msg.is_empty() {
            continue;
        }
        if matches!(user_msg, "/exit" | "/quit") {
            break;
        }
        if user_msg == "/clear" {
            history.clear();
            session.clear();
            eprintln!("[roton] conversation cleared");
            continue;
        }

        let prompt =
            runner
                .tokenizer
                .format_chat_prompt(system_prompt.as_deref(), &history, user_msg);
        let mut reply = String::new();
        let mut turn_sampler = sampler;
        turn_sampler.seed = sampler.seed.wrapping_add(turn);
        turn += 1;

        match runner.generate_with_session(
            &ctx,
            &mut session,
            &prompt,
            max_tokens,
            GenerateOptions {
                prefill,
                sampler: turn_sampler,
            },
            |piece| {
                reply.push_str(piece);
                let _ = write!(stdout, "{piece}");
                let _ = stdout.flush();
            },
        ) {
            Ok((_ids, stats)) => {
                println!();
                eprintln!(
                    "[roton] prefill: {} tok (cached {}, {:.1} tok/s) | decode: {} steps ({:.1} steps/s)",
                    stats.prompt_tokens,
                    stats.cached_prompt_tokens,
                    stats.prefill_tok_s(),
                    stats.decode_steps,
                    stats.decode_tok_s()
                );
                history.push((user_msg.to_string(), reply));
            }
            Err(e) => {
                eprintln!(
                    "
error: {e}"
                );
            }
        }
    }
    ExitCode::SUCCESS
}

fn cmd_serve(args: &[String]) -> ExitCode {
    if args.is_empty() {
        eprintln!(
            "usage: roton serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--max-ctx 4096] [--max-tokens 512] [--prefill-batch 64] [--prefill-backend auto|metal3|mpp] [--model-id NAME]"
        );
        return ExitCode::from(2);
    }
    let model_path = &args[0];
    let default_id = std::path::Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("roton-local")
        .to_string();

    let mut cfg = ServeConfig {
        host: "127.0.0.1".to_string(),
        port: 8080,
        model_id: default_id,
        max_ctx: 4096,
        default_max_tokens: 512,
        prefill: PrefillOptions {
            batch_size: 64,
            backend: None,
        },
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => {
                i += 1;
                match args.get(i) {
                    Some(h) => cfg.host = h.clone(),
                    None => {
                        eprintln!("error: --host expects an address");
                        return ExitCode::from(2);
                    }
                }
            }
            "--port" | "-p" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<u16>().ok()) {
                    Some(port) if port > 0 => cfg.port = port,
                    _ => {
                        eprintln!("error: --port expects a valid TCP port");
                        return ExitCode::from(2);
                    }
                }
            }
            "--max-ctx" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n > 0 => cfg.max_ctx = n,
                    _ => {
                        eprintln!("error: --max-ctx expects a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--max-tokens" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n) if n > 0 => cfg.default_max_tokens = n,
                    _ => {
                        eprintln!("error: --max-tokens expects a positive integer");
                        return ExitCode::from(2);
                    }
                }
            }
            "--prefill-batch" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                    Some(n @ 1..=512) => cfg.prefill.batch_size = n,
                    _ => {
                        eprintln!("error: --prefill-batch expects an integer in 1..=512");
                        return ExitCode::from(2);
                    }
                }
            }
            "--prefill-backend" => {
                i += 1;
                cfg.prefill.backend = match args.get(i).map(String::as_str) {
                    Some("auto") => None,
                    Some("metal3") => Some(BackendPath::Metal3Simdgroup),
                    Some("mpp") => Some(BackendPath::Metal4Mpp),
                    _ => {
                        eprintln!("error: --prefill-backend expects auto, metal3, or mpp");
                        return ExitCode::from(2);
                    }
                };
            }
            "--model-id" => {
                i += 1;
                match args.get(i) {
                    Some(m) => cfg.model_id = m.clone(),
                    None => {
                        eprintln!("error: --model-id expects a string");
                        return ExitCode::from(2);
                    }
                }
            }
            other => {
                eprintln!("error: unknown option {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    match run_server(model_path, cfg) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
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
        Some("run") => cmd_run(&args[1..]),
        Some("chat") => cmd_chat(&args[1..]),
        Some("serve") => cmd_serve(&args[1..]),
        Some("cluster") => cluster::command(&args[1..]),
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}
