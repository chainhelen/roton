use crate::{GqaConfig, MetalBuffer, MetalContext, QuantGemvConfig, QuantGemvKind};

/// Minimal self-contained Transformer hyperparameters for GPU decode execution.
#[derive(Debug, Clone, Copy)]
pub struct DecodeModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    /// Optional explicit head dimension (0 defaults to `hidden_size / num_heads`; required for Qwen3).
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_neox: bool,
    pub swiglu_clamp: f32,
}

impl DecodeModelConfig {
    pub fn head_dim(&self) -> usize {
        if self.head_dim > 0 {
            self.head_dim
        } else {
            self.hidden_size / self.num_heads
        }
    }

    pub fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim()
    }

    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim()
    }
}

/// Per-layer quantized weights residing in Metal unified memory.
pub struct MetalLayerWeights {
    pub attn_norm: MetalBuffer, // f32 [hidden_size]
    pub wq_q4: MetalBuffer,     // Q4_0 [hidden_size, hidden_size]
    pub wk_q4: MetalBuffer,     // Q4_0 [kv_dim, hidden_size]
    pub wv_q4: MetalBuffer,     // Q4_0 [kv_dim, hidden_size]
    pub wo_q4: MetalBuffer,     // Q4_0 [hidden_size, hidden_size]
    pub ffn_norm: MetalBuffer,  // f32 [hidden_size]
    pub w_gate_q4: MetalBuffer, // Q4_0 [intermediate_size, hidden_size]
    pub w_up_q4: MetalBuffer,   // Q4_0 [intermediate_size, hidden_size]
    pub w_down_q4: MetalBuffer, // Q4_0 [hidden_size, intermediate_size]
}

/// Complete quantized Transformer model ready for Apple Silicon GPU execution.
pub struct MetalTransformer {
    pub cfg: DecodeModelConfig,
    pub embed_table: Vec<f32>, // [vocab_size, hidden_size]
    pub layers: Vec<MetalLayerWeights>,
    pub final_norm: MetalBuffer, // f32 [hidden_size]
    pub lm_head_q8: MetalBuffer, // Q8_0 [vocab_size, hidden_size]
}

/// Per-layer KV cache and reusable scratch buffers for zero-allocation token decode.
pub struct DecodeState {
    pub k_caches: Vec<MetalBuffer>, // per-layer [max_seq_len, kv_dim]
    pub v_caches: Vec<MetalBuffer>, // per-layer [max_seq_len, kv_dim]
    pub x: MetalBuffer,
    pub x_norm: MetalBuffer,
    pub q: MetalBuffer,
    pub k: MetalBuffer,
    pub v: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub proj_out: MetalBuffer,
    pub gate: MetalBuffer,
    pub up: MetalBuffer,
    pub act: MetalBuffer,
    pub logits: MetalBuffer,
}

impl DecodeState {
    pub fn new(ctx: &MetalContext, cfg: DecodeModelConfig) -> Result<Self, String> {
        let kv_bytes = cfg.max_seq_len * cfg.kv_dim() * 4;
        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_caches.push(ctx.alloc_buffer(kv_bytes)?);
            v_caches.push(ctx.alloc_buffer(kv_bytes)?);
        }
        Ok(Self {
            k_caches,
            v_caches,
            x: ctx.alloc_buffer(cfg.hidden_size * 4)?,
            x_norm: ctx.alloc_buffer(cfg.hidden_size * 4)?,
            q: ctx.alloc_buffer(cfg.q_dim() * 4)?,
            k: ctx.alloc_buffer(cfg.kv_dim() * 4)?,
            v: ctx.alloc_buffer(cfg.kv_dim() * 4)?,
            attn_out: ctx.alloc_buffer(cfg.q_dim() * 4)?,
            proj_out: ctx.alloc_buffer(cfg.hidden_size * 4)?,
            gate: ctx.alloc_buffer(cfg.intermediate_size * 4)?,
            up: ctx.alloc_buffer(cfg.intermediate_size * 4)?,
            act: ctx.alloc_buffer(cfg.intermediate_size * 4)?,
            logits: ctx.alloc_buffer(cfg.vocab_size * 4)?,
        })
    }
}

impl MetalTransformer {
    /// Runs a single autoregressive forward step for `token_id` at sequence position `pos`,
    /// writing output logits into `state.logits` and returning the greedy argmax token id.
    pub fn forward_token(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        token_id: usize,
        pos: usize,
    ) -> Result<usize, String> {
        let cfg = self.cfg;
        if pos >= cfg.max_seq_len {
            return Err(format!("pos {pos} exceeds max_seq_len {}", cfg.max_seq_len));
        }
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let hd = cfg.head_dim();
        let ffn = cfg.intermediate_size;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Token embedding lookup
        let emb_slice = &self.embed_table[token_id * d..(token_id + 1) * d];
        state.x.copy_from_f32(emb_slice);

        let gemv_cfg = |out_dim: usize, in_dim: usize| QuantGemvConfig {
            out_dim: out_dim as u32,
            in_dim: in_dim as u32,
            w_byte_offset: 0,
            warmup_iters: 0,
            bench_iters: 1,
        };

        // 2. Encode all Transformer blocks + LM head in a single Metal command buffer
        ctx.batch_begin()?;
        let step_res: Result<(), String> = (|| {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                ctx.rmsnorm(
                    &state.x,
                    &layer.attn_norm,
                    &mut state.x_norm,
                    1,
                    d as u32,
                    cfg.rms_norm_eps,
                )?;

                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(d, d),
                    &layer.wq_q4,
                    &state.x_norm,
                    &mut state.q,
                )?;
                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(kv_d, d),
                    &layer.wk_q4,
                    &state.x_norm,
                    &mut state.k,
                )?;
                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(kv_d, d),
                    &layer.wv_q4,
                    &state.x_norm,
                    &mut state.v,
                )?;

                ctx.rope(
                    &mut state.q,
                    cfg.num_heads as u32,
                    hd as u32,
                    pos as u32,
                    cfg.rope_theta,
                    cfg.rope_neox,
                )?;
                ctx.rope(
                    &mut state.k,
                    cfg.num_kv_heads as u32,
                    hd as u32,
                    pos as u32,
                    cfg.rope_theta,
                    cfg.rope_neox,
                )?;

                ctx.kv_write(
                    &state.k,
                    &state.v,
                    &mut state.k_caches[layer_idx],
                    &mut state.v_caches[layer_idx],
                    kv_d as u32,
                    pos as u32,
                )?;

                ctx.gqa_decode(
                    &state.q,
                    &state.k_caches[layer_idx],
                    &state.v_caches[layer_idx],
                    &mut state.attn_out,
                    GqaConfig {
                        n_heads: cfg.num_heads as u32,
                        n_kv_heads: cfg.num_kv_heads as u32,
                        head_dim: hd as u32,
                        seq_len: (pos + 1) as u32,
                        scale,
                    },
                )?;

                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(d, d),
                    &layer.wo_q4,
                    &state.attn_out,
                    &mut state.proj_out,
                )?;
                ctx.add_residual(&mut state.x, &state.proj_out, d as u32)?;

                ctx.rmsnorm(
                    &state.x,
                    &layer.ffn_norm,
                    &mut state.x_norm,
                    1,
                    d as u32,
                    cfg.rms_norm_eps,
                )?;
                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(ffn, d),
                    &layer.w_gate_q4,
                    &state.x_norm,
                    &mut state.gate,
                )?;
                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(ffn, d),
                    &layer.w_up_q4,
                    &state.x_norm,
                    &mut state.up,
                )?;
                ctx.swiglu(
                    &state.gate,
                    &state.up,
                    &mut state.act,
                    ffn as u32,
                    cfg.swiglu_clamp,
                )?;
                ctx.quant_gemv(
                    QuantGemvKind::Q4_0,
                    gemv_cfg(d, ffn),
                    &layer.w_down_q4,
                    &state.act,
                    &mut state.proj_out,
                )?;
                ctx.add_residual(&mut state.x, &state.proj_out, d as u32)?;
            }

            // 3. Final RMSNorm + LM Head (Q8_0)
            ctx.rmsnorm(
                &state.x,
                &self.final_norm,
                &mut state.x_norm,
                1,
                d as u32,
                cfg.rms_norm_eps,
            )?;
            ctx.quant_gemv(
                QuantGemvKind::Q8_0,
                gemv_cfg(cfg.vocab_size, d),
                &self.lm_head_q8,
                &state.x_norm,
                &mut state.logits,
            )?;

            Ok(())
        })();
        let commit_res = ctx.batch_commit_wait();
        step_res?;
        commit_res?;

        // 4. Greedy argmax
        let logits = state.logits.as_f32_slice();
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        Ok(best_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roton_core::quant::{q4_0_gemv_cpu, q8_0_gemv_cpu, quantize_q4_0, quantize_q8_0};

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(31).wrapping_add(seed * 17)) % 41) as f32 - 20.0;
                x * scale
            })
            .collect()
    }

    fn rmsnorm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0 / (mean_sq + eps).sqrt();
        x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
    }

    fn rope_cpu(
        x: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        pos: usize,
        theta: f32,
        neox: bool,
    ) {
        let half = head_dim / 2;
        for h in 0..n_heads {
            for j in 0..half {
                let freq = theta.powf(-2.0 * (j as f32) / (head_dim as f32));
                let ang = (pos as f32) * freq;
                let (c, s) = (ang.cos(), ang.sin());
                let (i0, i1) = if neox {
                    (j, j + half)
                } else {
                    (j * 2, j * 2 + 1)
                };
                let v0 = x[h * head_dim + i0];
                let v1 = x[h * head_dim + i1];
                x[h * head_dim + i0] = v0 * c - v1 * s;
                x[h * head_dim + i1] = v0 * s + v1 * c;
            }
        }
    }

    #[test]
    fn end_to_end_multitoken_transformer_gpu_matches_cpu() {
        let ctx = MetalContext::new().expect("MetalContext");
        let cfg = DecodeModelConfig {
            vocab_size: 64,
            hidden_size: 128,
            intermediate_size: 256,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 0,
            max_seq_len: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_neox: true,
            swiglu_clamp: 7.0,
        };
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let ffn = cfg.intermediate_size;
        let hd = cfg.head_dim();

        let embed = det_vec(cfg.vocab_size * d, 1, 0.04);
        let final_norm_cpu = vec![1.0f32; d];
        let lm_head_q8_bytes = quantize_q8_0(&det_vec(cfg.vocab_size * d, 99, 0.03));

        struct CpuLayer {
            attn_norm: Vec<f32>,
            wq: Vec<u8>,
            wk: Vec<u8>,
            wv: Vec<u8>,
            wo: Vec<u8>,
            ffn_norm: Vec<f32>,
            wg: Vec<u8>,
            wu: Vec<u8>,
            wd: Vec<u8>,
        }

        let mut cpu_layers = Vec::new();
        let mut gpu_layers = Vec::new();
        let alloc_bytes = |bytes: &[u8]| -> MetalBuffer {
            let mut b = ctx.alloc_buffer(bytes.len()).unwrap();
            b.copy_from_bytes(bytes);
            b
        };
        let alloc_f32 = |vals: &[f32]| -> MetalBuffer {
            let mut b = ctx.alloc_buffer(vals.len() * 4).unwrap();
            b.copy_from_f32(vals);
            b
        };

        for l in 0..cfg.num_layers {
            let base = 10 + l * 10;
            let attn_norm = det_vec(d, base, 0.01)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let wq = quantize_q4_0(&det_vec(d * d, base + 1, 0.02));
            let wk = quantize_q4_0(&det_vec(kv_d * d, base + 2, 0.02));
            let wv = quantize_q4_0(&det_vec(kv_d * d, base + 3, 0.02));
            let wo = quantize_q4_0(&det_vec(d * d, base + 4, 0.02));
            let ffn_norm = det_vec(d, base + 5, 0.01)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect::<Vec<_>>();
            let wg = quantize_q4_0(&det_vec(ffn * d, base + 6, 0.02));
            let wu = quantize_q4_0(&det_vec(ffn * d, base + 7, 0.02));
            let wd = quantize_q4_0(&det_vec(d * ffn, base + 8, 0.02));

            gpu_layers.push(MetalLayerWeights {
                attn_norm: alloc_f32(&attn_norm),
                wq_q4: alloc_bytes(&wq),
                wk_q4: alloc_bytes(&wk),
                wv_q4: alloc_bytes(&wv),
                wo_q4: alloc_bytes(&wo),
                ffn_norm: alloc_f32(&ffn_norm),
                w_gate_q4: alloc_bytes(&wg),
                w_up_q4: alloc_bytes(&wu),
                w_down_q4: alloc_bytes(&wd),
            });
            cpu_layers.push(CpuLayer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                wg,
                wu,
                wd,
            });
        }

        let model = MetalTransformer {
            cfg,
            embed_table: embed.clone(),
            layers: gpu_layers,
            final_norm: alloc_f32(&final_norm_cpu),
            lm_head_q8: alloc_bytes(&lm_head_q8_bytes),
        };
        let mut gpu_state = DecodeState::new(&ctx, cfg).unwrap();

        let mut cpu_k_cache = vec![vec![0.0f32; cfg.max_seq_len * kv_d]; cfg.num_layers];
        let mut cpu_v_cache = vec![vec![0.0f32; cfg.max_seq_len * kv_d]; cfg.num_layers];

        // Autoregressive 4-token generation: token 5 -> next -> next -> next
        let mut tok = 5usize;
        let grp = cfg.num_heads / cfg.num_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        for pos in 0..4 {
            let gpu_next = model.forward_token(&ctx, &mut gpu_state, tok, pos).unwrap();

            // Exact CPU reference pass
            let mut x = embed[tok * d..(tok + 1) * d].to_vec();
            for (l, cl) in cpu_layers.iter().enumerate() {
                let xn = rmsnorm_cpu(&x, &cl.attn_norm, cfg.rms_norm_eps);
                let mut q = q4_0_gemv_cpu(&cl.wq, &xn, d, d);
                let mut k = q4_0_gemv_cpu(&cl.wk, &xn, kv_d, d);
                let v = q4_0_gemv_cpu(&cl.wv, &xn, kv_d, d);
                rope_cpu(
                    &mut q,
                    cfg.num_heads,
                    hd,
                    pos,
                    cfg.rope_theta,
                    cfg.rope_neox,
                );
                rope_cpu(
                    &mut k,
                    cfg.num_kv_heads,
                    hd,
                    pos,
                    cfg.rope_theta,
                    cfg.rope_neox,
                );

                cpu_k_cache[l][pos * kv_d..(pos + 1) * kv_d].copy_from_slice(&k);
                cpu_v_cache[l][pos * kv_d..(pos + 1) * kv_d].copy_from_slice(&v);

                let seq = pos + 1;
                let mut attn = vec![0.0f32; d];
                for h in 0..cfg.num_heads {
                    let kvh = h / grp;
                    let mut scores = vec![0.0f32; seq];
                    let mut m = f32::NEG_INFINITY;
                    for (t, sc) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += q[h * hd + j] * cpu_k_cache[l][t * kv_d + kvh * hd + j];
                        }
                        *sc = dot * scale;
                        m = m.max(*sc);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for (t, &w_t) in exps.iter().enumerate() {
                        let p = w_t / denom;
                        for j in 0..hd {
                            attn[h * hd + j] += p * cpu_v_cache[l][t * kv_d + kvh * hd + j];
                        }
                    }
                }
                let o = q4_0_gemv_cpu(&cl.wo, &attn, d, d);
                for (xi, oi) in x.iter_mut().zip(&o) {
                    *xi += oi;
                }

                let xn2 = rmsnorm_cpu(&x, &cl.ffn_norm, cfg.rms_norm_eps);
                let gate = q4_0_gemv_cpu(&cl.wg, &xn2, ffn, d);
                let up = q4_0_gemv_cpu(&cl.wu, &xn2, ffn, d);
                let act: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| {
                        let gc = g.min(cfg.swiglu_clamp);
                        let uc = u.clamp(-cfg.swiglu_clamp, cfg.swiglu_clamp);
                        (gc / (1.0 + (-gc).exp())) * uc
                    })
                    .collect();
                let down = q4_0_gemv_cpu(&cl.wd, &act, d, ffn);
                for (xi, di) in x.iter_mut().zip(&down) {
                    *xi += di;
                }
            }
            let x_fin = rmsnorm_cpu(&x, &final_norm_cpu, cfg.rms_norm_eps);
            let cpu_logits = q8_0_gemv_cpu(&lm_head_q8_bytes, &x_fin, cfg.vocab_size, d);
            let cpu_next = cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;

            let max_logit_err = gpu_state
                .logits
                .as_f32_slice()
                .iter()
                .zip(&cpu_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                gpu_next, cpu_next,
                "token mismatch at step {pos}: gpu={gpu_next}, cpu={cpu_next} (max_err={max_logit_err})"
            );
            assert!(
                max_logit_err < 1e-3,
                "logit drift at step {pos}: max_err={max_logit_err}"
            );
            tok = gpu_next;
        }
    }
}
