use super::*;
use crate::{BackendPath, GemmConfig, check_timing, empty_timing, ffi};

/// Chunked FP16 GEMM prefill is opt-in; single-token decode stays quantized FP32 GEMV.
#[derive(Debug, Clone, Copy)]
pub struct PrefillOptions {
    /// 1 preserves the original sequential path. Valid range: 1..=512.
    pub batch_size: usize,
    /// None selects MPP when its pipeline compiled, otherwise Metal 3.
    pub backend: Option<BackendPath>,
}

impl Default for PrefillOptions {
    fn default() -> Self {
        Self {
            batch_size: 1,
            backend: None,
        }
    }
}

impl PrefillOptions {
    pub(super) fn validate(self) -> Result<(), String> {
        if !(1..=512).contains(&self.batch_size) {
            return Err("prefill batch size must be in 1..=512".into());
        }
        if self.backend == Some(BackendPath::Metal4MppW8A16) {
            return Err("GGUF prefill supports FP16 MPP or Metal 3, not raw int8 GEMM".into());
        }
        Ok(())
    }
}

// Reused across layers/chunks; no expanded model cache. All products are checked
// before allocation. Reject >512 MiB scratch instead of silently expanding RAM.
struct Scratch {
    x: MetalBuffer,
    norm: MetalBuffer,
    q: MetalBuffer,
    k: MetalBuffer,
    v: MetalBuffer,
    attn: MetalBuffer,
    proj: MetalBuffer,
    gate: MetalBuffer,
    up: MetalBuffer,
    act: MetalBuffer,
    a: MetalBuffer,
    w: MetalBuffer,
    bytes: usize,
}

impl Scratch {
    fn new(ctx: &MetalContext, cfg: DecodeModelConfig, rows: usize) -> Result<Self, String> {
        let d = cfg.hidden_size;
        let q = cfg.q_dim();
        let f = cfg.intermediate_size;
        let kv = cfg.kv_dim();
        let max_k = d.max(q).max(f);
        let max_n = d.max(q).max(f);
        let elements = [
            (rows, d, 4),
            (rows, d, 4),
            (rows, q, 4),
            (rows, kv, 4),
            (rows, kv, 4),
            (rows, q, 4),
            (rows, d, 4),
            (rows, f, 4),
            (rows, f, 4),
            (rows, f, 4),
            (rows, max_k, 2),
            (max_k, max_n, 2),
        ];
        let mut sizes = Vec::new();
        for (a, b, size) in elements {
            let n = a
                .checked_mul(b)
                .filter(|&n| n <= u32::MAX as usize - 255)
                .and_then(|n| n.checked_mul(size))
                .ok_or("prefill dimensions exceed GPU index range")?;
            sizes.push(n);
        }
        let bytes: usize = sizes.iter().sum();
        if bytes > 512 * 1024 * 1024 {
            return Err(format!(
                "prefill scratch needs {:.1} MiB (limit 512 MiB); use --prefill-batch 1",
                bytes as f64 / 1048576.0
            ));
        }
        let mut buffers = sizes.into_iter().map(|n| ctx.alloc_buffer(n));
        Ok(Self {
            x: buffers.next().unwrap()?,
            norm: buffers.next().unwrap()?,
            q: buffers.next().unwrap()?,
            k: buffers.next().unwrap()?,
            v: buffers.next().unwrap()?,
            attn: buffers.next().unwrap()?,
            proj: buffers.next().unwrap()?,
            gate: buffers.next().unwrap()?,
            up: buffers.next().unwrap()?,
            act: buffers.next().unwrap()?,
            a: buffers.next().unwrap()?,
            w: buffers.next().unwrap()?,
            bytes,
        })
    }
}

impl GgufRunner {
    // All buffers stay alive until commit_wait, including on dispatch errors.
    pub(super) fn prefill_batched(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        ids: &[u32],
        start_pos: usize,
        options: PrefillOptions,
    ) -> Result<(u32, BackendPath, usize), String> {
        options.validate()?;
        let cfg = self.cfg;
        if ids.is_empty() || ids.len() > cfg.max_seq_len {
            return Err("prefill token count must be in 1..=max_seq_len".into());
        }
        if ids.iter().any(|&t| t as usize >= cfg.vocab_size) {
            return Err("prefill token id out of range".into());
        }
        let has_mpp = unsafe { ffi::roton_has_mpp(ctx.raw) != 0 };
        let backend = options.backend.unwrap_or(if has_mpp {
            BackendPath::Metal4Mpp
        } else {
            BackendPath::Metal3Simdgroup
        });
        if backend == BackendPath::Metal4Mpp && !has_mpp {
            return Err("MPP prefill is unavailable; use --prefill-backend metal3".into());
        }
        let mut s = Scratch::new(ctx, cfg, options.batch_size.min(ids.len()))?;
        let d = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let hd = cfg.head_dim();
        let f = cfg.intermediate_size;
        let kv = cfg.kv_dim();
        for (chunk, tokens) in ids.chunks(options.batch_size).enumerate() {
            let rel = chunk * options.batch_size;
            let pos = start_pos + rel;
            let rows = tokens.len();
            for (row, &token) in tokens.iter().enumerate() {
                let off = self.emb_offset.ok_or("missing input embeddings")?
                    + token as usize * self.emb_row_bytes;
                dequantize_row_to_f32(
                    self.emb_dtype,
                    &self.mapped.mmap.as_slice()[off..off + self.emb_row_bytes],
                    &mut s.x.as_f32_slice_mut()[row * d..(row + 1) * d],
                )?;
            }
            ctx.batch_begin()?;
            let result = (|| -> Result<(), String> {
                for (i, layer) in self.layers.iter().enumerate() {
                    let norm_cfg = |offset| RmsNormConfig {
                        n_rows: rows as u32,
                        dim: d as u32,
                        eps: cfg.rms_norm_eps,
                        w_byte_offset: offset,
                    };
                    ctx.rmsnorm_with_config(
                        &s.x,
                        &self.weights_buf,
                        &mut s.norm,
                        norm_cfg(layer.attn_norm_off),
                    )?;
                    // GPU staging is encoded before each GEMM; scratch reuse is ordered
                    // within the serial compute encoder, with no CPU writes in flight.
                    let mut proj = |mat: MatrixRef, n, k, x: &MetalBuffer, y: &mut MetalBuffer| {
                        self.prefill_proj(ctx, backend, mat, [rows, n, k], x, y, &mut s.a, &mut s.w)
                    };
                    proj(layer.wq, q_dim, d, &s.norm, &mut s.q)?;
                    proj(layer.wk, kv, d, &s.norm, &mut s.k)?;
                    proj(layer.wv, kv, d, &s.norm, &mut s.v)?;
                    if let Some(off) = layer.q_bias_off {
                        ctx.add_bias_rows(
                            &mut s.q,
                            &self.weights_buf,
                            off,
                            (rows * q_dim) as u32,
                            q_dim as u32,
                        )?;
                    }
                    if let Some(off) = layer.k_bias_off {
                        ctx.add_bias_rows(
                            &mut s.k,
                            &self.weights_buf,
                            off,
                            (rows * kv) as u32,
                            kv as u32,
                        )?;
                    }
                    if let Some(off) = layer.v_bias_off {
                        ctx.add_bias_rows(
                            &mut s.v,
                            &self.weights_buf,
                            off,
                            (rows * kv) as u32,
                            kv as u32,
                        )?;
                    }
                    if let Some(off) = layer.q_norm_off {
                        ctx.rmsnorm_heads(
                            &mut s.q,
                            &self.weights_buf,
                            off,
                            (rows * cfg.num_heads) as u32,
                            hd as u32,
                            cfg.rms_norm_eps,
                        )?;
                    }
                    if let Some(off) = layer.k_norm_off {
                        ctx.rmsnorm_heads(
                            &mut s.k,
                            &self.weights_buf,
                            off,
                            (rows * cfg.num_kv_heads) as u32,
                            hd as u32,
                            cfg.rms_norm_eps,
                        )?;
                    }
                    let mut timing = empty_timing();
                    unsafe {
                        ffi::roton_op_prefill_attention(
                            ctx.raw,
                            s.q.raw,
                            s.k.raw,
                            s.v.raw,
                            state.k_caches[i].raw,
                            state.v_caches[i].raw,
                            s.attn.raw,
                            rows as u32,
                            pos as u32,
                            cfg.num_heads as u32,
                            cfg.num_kv_heads as u32,
                            cfg.head_dim() as u32,
                            cfg.rope_theta,
                            u32::from(cfg.rope_neox),
                            &mut timing,
                        );
                    }
                    check_timing(&timing)?;
                    proj(layer.wo, d, q_dim, &s.attn, &mut s.proj)?;
                    ctx.add_residual(&mut s.x, &s.proj, (rows * d) as u32)?;
                    ctx.rmsnorm_with_config(
                        &s.x,
                        &self.weights_buf,
                        &mut s.norm,
                        norm_cfg(layer.ffn_norm_off),
                    )?;
                    proj(layer.w_gate, f, d, &s.norm, &mut s.gate)?;
                    proj(layer.w_up, f, d, &s.norm, &mut s.up)?;
                    ctx.swiglu(
                        &s.gate,
                        &s.up,
                        &mut s.act,
                        (rows * f) as u32,
                        cfg.swiglu_clamp,
                    )?;
                    proj(layer.w_down, d, f, &s.act, &mut s.proj)?;
                    ctx.add_residual(&mut s.x, &s.proj, (rows * d) as u32)?;
                }
                Ok(())
            })();
            let commit = ctx.batch_commit_wait();
            result?;
            commit?;
            if rel + rows == ids.len() {
                state
                    .x
                    .copy_from_f32(&s.x.as_f32_slice()[(rows - 1) * d..rows * d]);
            }
        }
        // Only the final prompt position needs logits; retain the packed GEMV head.
        ctx.batch_begin()?;
        let result = (|| -> Result<(), String> {
            ctx.rmsnorm_with_config(
                &state.x,
                &self.weights_buf,
                &mut state.x_norm,
                RmsNormConfig {
                    n_rows: 1,
                    dim: d as u32,
                    eps: cfg.rms_norm_eps,
                    w_byte_offset: self.output_norm_off.ok_or("missing output norm")?,
                },
            )?;
            self.dispatch_proj(
                ctx,
                self.lm_head.ok_or("missing LM head")?,
                cfg.vocab_size,
                d,
                &state.x_norm,
                &mut state.logits,
            )
        })();
        let commit = ctx.batch_commit_wait();
        result?;
        commit?;
        let mut next = 0;
        let mut best = f32::NEG_INFINITY;
        for (i, &value) in state.logits.as_f32_slice().iter().enumerate() {
            if value > best {
                best = value;
                next = i as u32;
            }
        }
        Ok((next, backend, s.bytes))
    }

    #[allow(clippy::too_many_arguments)] // Explicit input/output and reusable staging buffers.
    fn prefill_proj(
        &self,
        ctx: &MetalContext,
        backend: BackendPath,
        mat: MatrixRef,
        shape: [usize; 3],
        x: &MetalBuffer,
        y: &mut MetalBuffer,
        a: &mut MetalBuffer,
        w: &mut MetalBuffer,
    ) -> Result<(), String> {
        let [m, n, k] = shape.map(|v| v as u32);
        let mut timing = empty_timing();
        unsafe {
            ffi::roton_op_prefill_pack(
                ctx.raw,
                mat.kind.code() as u32,
                self.weights_buf.raw,
                mat.offset,
                x.raw,
                a.raw,
                w.raw,
                m,
                n,
                k,
                &mut timing,
            );
        }
        check_timing(&timing)?;
        ctx.gemm(
            backend,
            GemmConfig {
                m,
                n,
                k,
                warmup_iters: 0,
                bench_iters: 1,
            },
            a,
            w,
            y,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roton_core::quant::{f16_to_f32, f32_to_f16, quantize_q4_0, quantize_q8_0};

    #[test]
    fn packed_prefill_gemm_matches_cpu_all_dtypes_and_tail_tiles() {
        let ctx = MetalContext::new().unwrap();
        let large = DecodeModelConfig {
            vocab_size: 32,
            hidden_size: 8192,
            intermediate_size: 32768,
            num_layers: 1,
            num_heads: 64,
            num_kv_heads: 8,
            head_dim: 0,
            max_seq_len: 128,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_neox: false,
            swiglu_clamp: 0.0,
        };
        // Reject oversized staging before allocating any of its GPU buffers.
        assert!(
            Scratch::new(&ctx, large, 64)
                .err()
                .unwrap()
                .contains("limit 512 MiB")
        );
        let (n, k) = (5, 512);
        let floats: Vec<f32> = (0..n * k)
            .map(|i| ((i * 17 % 61) as f32 - 30.0) * 0.01)
            .collect();
        let mut cases = vec![
            (
                GgmlType::F32,
                floats
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            (
                GgmlType::F16,
                floats
                    .iter()
                    .flat_map(|&v| f32_to_f16(v).to_le_bytes())
                    .collect(),
            ),
            (GgmlType::Q8_0, quantize_q8_0(&floats)),
            (GgmlType::Q4_0, quantize_q4_0(&floats)),
        ];
        for (dtype, block, scale_offset) in [(GgmlType::Q4K, 144, 0), (GgmlType::Q6K, 210, 208)] {
            let mut data: Vec<u8> = (0..n * k / 256 * block)
                .map(|i| (i * 37 + 17) as u8)
                .collect();
            for b in data.chunks_mut(block) {
                b[scale_offset..scale_offset + 2]
                    .copy_from_slice(&f32_to_f16(0.0005).to_le_bytes());
                if dtype == GgmlType::Q4K {
                    b[2..4].copy_from_slice(&f32_to_f16(0.0002).to_le_bytes());
                }
            }
            cases.push((dtype, data));
        }
        for (dtype, bytes, block, values) in [
            (
                GgmlType::Q5_0,
                include_bytes!("../../../roton-core/tests/fixtures/q5_0.bin").as_slice(),
                22,
                32,
            ),
            (
                GgmlType::Q5_1,
                include_bytes!("../../../roton-core/tests/fixtures/q5_1.bin").as_slice(),
                24,
                32,
            ),
            (
                GgmlType::Q5K,
                include_bytes!("../../../roton-core/tests/fixtures/q5_k.bin").as_slice(),
                176,
                256,
            ),
        ] {
            let len = n * k / values * block;
            cases.push((dtype, bytes.iter().copied().cycle().take(len).collect()));
        }
        let mut backends = vec![BackendPath::Metal3Simdgroup];
        if unsafe { ffi::roton_has_mpp(ctx.raw) != 0 } {
            backends.push(BackendPath::Metal4Mpp);
        }
        for (dtype, data) in cases {
            let kind = QuantGemvKind::from_ggml_type(dtype).unwrap();
            let mut weights = vec![0.0; n * k];
            dequantize_row_to_f32(dtype, &data, &mut weights).unwrap();
            let weights: Vec<f32> = weights
                .into_iter()
                .map(|v| f16_to_f32(f32_to_f16(v)))
                .collect();
            let mut bw = ctx.alloc_buffer(data.len() + 256).unwrap();
            let mut offset_data = vec![0; 256];
            offset_data.extend_from_slice(&data);
            bw.copy_from_bytes(&offset_data);
            for m in [1, 3, 33, 65] {
                let x: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 13 % 43) as f32 - 21.0) * 0.01)
                    .collect();
                let mut bx = ctx.alloc_buffer(x.len() * 4).unwrap();
                bx.copy_from_f32(&x);
                let mut ba = ctx.alloc_buffer(x.len() * 2 + 4).unwrap();
                let mut bt = ctx.alloc_buffer(n * k * 2 + 4).unwrap();
                let mut by = ctx.alloc_buffer((m * n + 1) * 4).unwrap();
                let reference: Vec<f32> = (0..m * n)
                    .map(|i| {
                        (0..k)
                            .map(|j| {
                                f16_to_f32(f32_to_f16(x[i / n * k + j])) as f64
                                    * weights[i % n * k + j] as f64
                            })
                            .sum::<f64>() as f32
                    })
                    .collect();
                for &backend in &backends {
                    ba.copy_from_bytes(&vec![0x55; x.len() * 2 + 4]);
                    bt.copy_from_bytes(&vec![0x55; n * k * 2 + 4]);
                    by.copy_from_f32(&vec![12345.0; m * n + 1]);
                    ctx.batch_begin().unwrap();
                    let mut timing = empty_timing();
                    unsafe {
                        ffi::roton_op_prefill_pack(
                            ctx.raw,
                            kind.code() as u32,
                            bw.raw,
                            256,
                            bx.raw,
                            ba.raw,
                            bt.raw,
                            m as u32,
                            n as u32,
                            k as u32,
                            &mut timing,
                        );
                    }
                    check_timing(&timing).unwrap();
                    ctx.gemm(
                        backend,
                        GemmConfig {
                            m: m as u32,
                            n: n as u32,
                            k: k as u32,
                            warmup_iters: 0,
                            bench_iters: 1,
                        },
                        &ba,
                        &bt,
                        &mut by,
                    )
                    .unwrap();
                    ctx.batch_commit_wait().unwrap();
                    for (&a, &b) in by.as_f32_slice()[..m * n].iter().zip(&reference) {
                        assert!(
                            (a - b).abs() < 0.0001 + 0.0001 * b.abs(),
                            "{dtype} {backend} M={m}: {a} != {b}"
                        );
                    }
                    assert_eq!(by.as_f32_slice()[m * n], 12345.0);
                    assert_eq!(&ba.as_bytes()[x.len() * 2..], &[0x55; 4]);
                    assert_eq!(&bt.as_bytes()[n * k * 2..], &[0x55; 4]);
                }
            }
        }
    }

    #[test]
    fn chunk_attention_is_causal_and_preserves_prefix_and_unused_cache() {
        let ctx = MetalContext::new().unwrap();
        let (heads, kv_heads, hd, pos, rows, capacity) = (6, 2, 64, 3, 5, 10);
        let d = heads * hd;
        let kv = kv_heads * hd;
        let values = |n, seed| {
            (0..n)
                .map(|i| ((i * 17 + seed) % 53) as f32 * 0.02 - 0.5)
                .collect::<Vec<_>>()
        };
        for neox in [false, true] {
            let q0 = values(rows * d, 1);
            let k0 = values(rows * kv, 3);
            let v0 = values(rows * kv, 5);
            let prefix_k = values(capacity * kv, 7);
            let prefix_v = values(capacity * kv, 9);
            let buffer = |values: &[f32]| {
                let mut b = ctx.alloc_buffer(values.len() * 4).unwrap();
                b.copy_from_f32(values);
                b
            };
            let q = buffer(&q0);
            let k = buffer(&k0);
            let v = buffer(&v0);
            let kc = buffer(&prefix_k);
            let vc = buffer(&prefix_v);
            let y = buffer(&vec![12345.0; rows * d + 1]);
            let mut timing = empty_timing();
            unsafe {
                ffi::roton_op_prefill_attention(
                    ctx.raw,
                    q.raw,
                    k.raw,
                    v.raw,
                    kc.raw,
                    vc.raw,
                    y.raw,
                    rows as u32,
                    pos as u32,
                    heads as u32,
                    kv_heads as u32,
                    hd as u32,
                    10000.0,
                    u32::from(neox),
                    &mut timing,
                );
            }
            check_timing(&timing).unwrap();
            // Independent scalar RoPE + full softmax CPU reference for every query.
            let rotate = |input: &[f32], width, nh| {
                let mut x = input.to_vec();
                for t in 0..rows {
                    for h in 0..nh {
                        for j in 0..hd / 2 {
                            let a = t * width + h * hd + if neox { j } else { 2 * j };
                            let b = t * width + h * hd + if neox { j + hd / 2 } else { 2 * j + 1 };
                            let angle =
                                (pos + t) as f32 * 10000.0f32.powf(-2.0 * j as f32 / hd as f32);
                            let (sn, cs) = angle.sin_cos();
                            let (u, v) = (x[a], x[b]);
                            x[a] = u * cs - v * sn;
                            x[b] = u * sn + v * cs;
                        }
                    }
                }
                x
            };
            let qr = rotate(&q0, d, heads);
            let kr = rotate(&k0, kv, kv_heads);
            let mut expected_k = prefix_k.clone();
            let mut expected_v = prefix_v.clone();
            expected_k[pos * kv..(pos + rows) * kv].copy_from_slice(&kr);
            expected_v[pos * kv..(pos + rows) * kv].copy_from_slice(&v0);
            for (a, b) in kc.as_f32_slice().iter().zip(&expected_k) {
                assert!((a - b).abs() < 1e-6);
            }
            assert_eq!(vc.as_f32_slice(), expected_v);
            for t in 0..rows {
                for h in 0..heads {
                    let kh = h / (heads / kv_heads);
                    let qi = t * d + h * hd;
                    let scores: Vec<f64> = (0..=pos + t)
                        .map(|s| {
                            (0..hd)
                                .map(|j| {
                                    qr[qi + j] as f64 * expected_k[s * kv + kh * hd + j] as f64
                                })
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let probs: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
                    let denom: f64 = probs.iter().sum();
                    for j in 0..hd {
                        let want = probs
                            .iter()
                            .enumerate()
                            .map(|(s, p)| p / denom * expected_v[s * kv + kh * hd + j] as f64)
                            .sum::<f64>() as f32;
                        assert!(
                            (y.as_f32_slice()[qi + j] - want).abs() < 1e-5,
                            "query {t} head {h} dim {j}"
                        );
                    }
                }
            }
            assert_eq!(y.as_f32_slice()[rows * d], 12345.0);
        }
    }

    #[test]
    fn invalid_prefill_options_are_rejected() {
        for size in [0, 513, usize::MAX] {
            assert!(
                PrefillOptions {
                    batch_size: size,
                    backend: None
                }
                .validate()
                .is_err()
            );
        }
        assert!(
            PrefillOptions {
                batch_size: 64,
                backend: Some(BackendPath::Metal4MppW8A16)
            }
            .validate()
            .is_err()
        );
    }
}
