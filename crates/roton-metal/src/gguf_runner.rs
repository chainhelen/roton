mod prefill;
mod stage;
pub use prefill::PrefillOptions;
pub use stage::GgufStage;

use std::path::Path;
use std::time::Instant;

use roton_core::gguf::{MappedGguf, TransformerConfig};
use roton_core::quant::{GgmlType, dequantize_row_to_f32};
use roton_core::sampler::{Sampler, SamplerConfig};
use roton_core::tokenizer::Tokenizer;

use crate::transformer::{DecodeModelConfig, DecodeState};
use crate::{GqaConfig, MetalBuffer, MetalContext, QuantGemvConfig, QuantGemvKind, RmsNormConfig};

#[derive(Debug, Clone, Copy)]
struct MatrixRef {
    offset: usize,
    kind: QuantGemvKind,
}

#[derive(Debug, Clone, Copy)]
struct LayerRefs {
    attn_norm_off: usize,
    wq: MatrixRef,
    wk: MatrixRef,
    wv: MatrixRef,
    q_bias_off: Option<usize>,
    k_bias_off: Option<usize>,
    v_bias_off: Option<usize>,
    q_norm_off: Option<usize>,
    k_norm_off: Option<usize>,
    wo: MatrixRef,
    ffn_norm_off: usize,
    w_gate: MatrixRef,
    w_up: MatrixRef,
    w_down: MatrixRef,
}

#[derive(Debug, Clone, Copy)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_backend: Option<crate::BackendPath>,
    /// Temporary FP16 staging and batched activations, excluding the KV cache.
    pub prefill_scratch_bytes: usize,
    /// Forward steps after prefill, including a step that predicts a stop token.
    pub decode_steps: usize,
    /// Model execution time only; excludes streaming callbacks.
    pub decode_ms: f64,
}

impl GenerateStats {
    pub fn evaluated_prompt_tokens(&self) -> usize {
        self.prompt_tokens.saturating_sub(self.cached_prompt_tokens)
    }

    pub fn prefill_tok_s(&self) -> f64 {
        if self.prefill_ms > 0.0 {
            (self.evaluated_prompt_tokens() as f64) / (self.prefill_ms * 1e-3)
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 {
            (self.decode_steps as f64) / (self.decode_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Persistent GPU KV-cache session enabling longest-common-prefix reuse across chat turns
/// and OpenAI/Anthropic HTTP requests.

#[derive(Debug, Clone, Copy, Default)]
pub struct GenerateOptions {
    pub prefill: PrefillOptions,
    pub sampler: SamplerConfig,
}

pub struct CachedDecodeSession {
    state: DecodeState,
    cached_tokens: Vec<u32>,
}

impl CachedDecodeSession {
    pub fn new(ctx: &MetalContext, runner: &GgufRunner) -> Result<Self, String> {
        Ok(Self {
            state: DecodeState::new(ctx, runner.cfg)?,
            cached_tokens: Vec::new(),
        })
    }

    pub fn clear(&mut self) {
        self.cached_tokens.clear();
    }

    pub fn cached_len(&self) -> usize {
        self.cached_tokens.len()
    }
}

pub struct GgufRunner {
    // Field drop order matters: `weights_buf` holds a zero-copy view of `mapped`,
    // so `weights_buf` MUST be declared before `mapped` to drop first.
    weights_buf: MetalBuffer,
    mapped: MappedGguf,
    pub tokenizer: Tokenizer,
    pub cfg: DecodeModelConfig,
    emb_dtype: GgmlType,
    emb_offset: Option<usize>,
    emb_row_bytes: usize,
    layers: Vec<LayerRefs>,
    output_norm_off: Option<usize>,
    lm_head: Option<MatrixRef>,
    stop_tokens: Vec<u32>,
}

fn require_matrix(mapped: &MappedGguf, name: &str) -> Result<MatrixRef, String> {
    let t = mapped
        .file
        .tensor(name)
        .ok_or_else(|| format!("missing required GGUF tensor: {name}"))?;
    let kind = QuantGemvKind::from_ggml_type(t.dtype)
        .ok_or_else(|| format!("unsupported matrix dtype {} for tensor {name}", t.dtype))?;
    let offset = mapped
        .tensor_file_offset(name)
        .ok_or_else(|| format!("invalid file offset for tensor {name}"))?;
    Ok(MatrixRef { offset, kind })
}

fn optional_f32_vec_offset(mapped: &MappedGguf, name: &str) -> Result<Option<usize>, String> {
    let Some(t) = mapped.file.tensor(name) else {
        return Ok(None);
    };
    if t.dtype != GgmlType::F32 {
        return Err(format!(
            "expected F32 1D tensor for {name}, found {}",
            t.dtype
        ));
    }
    let off = mapped
        .tensor_file_offset(name)
        .ok_or_else(|| format!("invalid file offset for tensor {name}"))?;
    Ok(Some(off))
}

fn require_f32_norm_offset(mapped: &MappedGguf, name: &str) -> Result<usize, String> {
    let t = mapped
        .file
        .tensor(name)
        .ok_or_else(|| format!("missing required GGUF norm tensor: {name}"))?;
    if t.dtype != GgmlType::F32 {
        return Err(format!(
            "expected F32 norm weight for {name}, found {}",
            t.dtype
        ));
    }
    mapped
        .tensor_file_offset(name)
        .ok_or_else(|| format!("invalid file offset for tensor {name}"))
}

fn validate_tensor(mapped: &MappedGguf, name: &str, dims: &[u64]) -> Result<(), String> {
    let tensor = mapped
        .file
        .tensor(name)
        .ok_or_else(|| format!("missing tensor: {name}"))?;
    if tensor.dims != dims {
        return Err(format!(
            "tensor {name}: expected shape {dims:?}, found {:?}",
            tensor.dims
        ));
    }
    let (block, _) = tensor
        .dtype
        .block_layout()
        .ok_or_else(|| format!("unknown dtype for {name}"))?;
    if dims.is_empty() || dims.contains(&0) || !dims[0].is_multiple_of(block) {
        return Err(format!("invalid quantization block alignment for {name}"));
    }
    mapped
        .tensor_bytes(name)
        .ok_or_else(|| format!("tensor {name} exceeds GGUF file bounds"))?;
    Ok(())
}

fn validate_supported_config(tcfg: &TransformerConfig) -> Result<(), String> {
    if !matches!(tcfg.architecture.as_str(), "llama" | "qwen2" | "qwen3") {
        return Err(format!(
            "unsupported GGUF architecture '{}' (supported dense architectures: 'llama', 'qwen2', 'qwen3')",
            tcfg.architecture
        ));
    }
    if tcfg.expert_count.is_some() {
        return Err("MoE GGUF models are not yet enabled in dense GgufRunner".to_string());
    }
    if tcfg.hidden_size == 0
        || tcfg.num_heads == 0
        || tcfg.num_kv_heads == 0
        || tcfg.num_layers == 0
        || tcfg.intermediate_size == 0
        || tcfg.head_dim == 0
        || !tcfg.num_heads.is_multiple_of(tcfg.num_kv_heads)
        || !tcfg.head_dim.is_multiple_of(2)
        || tcfg.head_dim > 256
    {
        return Err("invalid transformer head/hidden dimensions in GGUF metadata".to_string());
    }
    Ok(())
}

impl GgufRunner {
    pub fn load<P: AsRef<Path>>(
        ctx: &MetalContext,
        path: P,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_layers(ctx, path.as_ref(), max_seq_len, None)
    }

    fn load_layers(
        ctx: &MetalContext,
        path: &Path,
        max_seq_len: usize,
        selected: Option<std::ops::Range<usize>>,
    ) -> Result<Self, String> {
        if max_seq_len == 0 || max_seq_len > u32::MAX as usize {
            return Err("max_seq_len must be in 1..=u32::MAX".into());
        }
        let mapped = MappedGguf::open(path).map_err(|e| format!("failed to open GGUF: {e}"))?;
        let tcfg = mapped
            .file
            .transformer_config()
            .ok_or_else(|| "GGUF missing standard transformer metadata keys".to_string())?;
        validate_supported_config(&tcfg)?;

        let range = selected.clone().unwrap_or(0..tcfg.num_layers);
        if range.is_empty() || range.end > tcfg.num_layers {
            return Err(format!(
                "invalid layer range {range:?}; model has {} layers",
                tcfg.num_layers
            ));
        }
        let first = range.start == 0;
        let last = range.end == tcfg.num_layers;
        let tokenizer = Tokenizer::from_gguf(&mapped.file)?;

        let emb_tensor = mapped
            .file
            .tensor("token_embd.weight")
            .ok_or_else(|| "missing required GGUF tensor: token_embd.weight".to_string())?;
        if emb_tensor.dims.len() < 2 {
            return Err("token_embd.weight must be 2D".to_string());
        }
        let emb_cols = emb_tensor.dims[0] as usize;
        let vocab_size = emb_tensor.dims[1] as usize;
        if emb_cols != tcfg.hidden_size {
            return Err(format!(
                "token_embd.weight dim[0]={emb_cols} != hidden_size={}",
                tcfg.hidden_size
            ));
        }
        let emb_dtype = emb_tensor.dtype;
        let emb_row_bytes = emb_dtype
            .tensor_bytes(tcfg.hidden_size as u64)
            .ok_or_else(|| format!("unsupported token_embd.weight dtype {emb_dtype}"))?
            as usize;

        // Stage mappings contain only this range's weights. The source mapping is dropped.
        let mapped = if selected.is_some() {
            stage::compact_weights(mapped, range.clone(), first, last)?
        } else {
            mapped
        };
        let emb_offset = if first {
            Some(
                mapped
                    .tensor_file_offset("token_embd.weight")
                    .ok_or_else(|| "invalid token_embd.weight offset".to_string())?,
            )
        } else {
            None
        };
        let lm_head = if last {
            Some(require_matrix(
                &mapped,
                if mapped.file.tensor("output.weight").is_some() {
                    "output.weight"
                } else {
                    "token_embd.weight"
                },
            )?)
        } else {
            None
        };
        let output_norm_off = if last {
            Some(require_f32_norm_offset(&mapped, "output_norm.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(range.len());
        for i in range.clone() {
            layers.push(LayerRefs {
                attn_norm_off: require_f32_norm_offset(
                    &mapped,
                    &format!("blk.{i}.attn_norm.weight"),
                )?,
                wq: require_matrix(&mapped, &format!("blk.{i}.attn_q.weight"))?,
                wk: require_matrix(&mapped, &format!("blk.{i}.attn_k.weight"))?,
                wv: require_matrix(&mapped, &format!("blk.{i}.attn_v.weight"))?,
                q_bias_off: optional_f32_vec_offset(&mapped, &format!("blk.{i}.attn_q.bias"))?,
                k_bias_off: optional_f32_vec_offset(&mapped, &format!("blk.{i}.attn_k.bias"))?,
                v_bias_off: optional_f32_vec_offset(&mapped, &format!("blk.{i}.attn_v.bias"))?,
                q_norm_off: optional_f32_vec_offset(
                    &mapped,
                    &format!("blk.{i}.attn_q_norm.weight"),
                )?,
                k_norm_off: optional_f32_vec_offset(
                    &mapped,
                    &format!("blk.{i}.attn_k_norm.weight"),
                )?,
                wo: require_matrix(&mapped, &format!("blk.{i}.attn_output.weight"))?,
                ffn_norm_off: require_f32_norm_offset(
                    &mapped,
                    &format!("blk.{i}.ffn_norm.weight"),
                )?,
                w_gate: require_matrix(&mapped, &format!("blk.{i}.ffn_gate.weight"))?,
                w_up: require_matrix(&mapped, &format!("blk.{i}.ffn_up.weight"))?,
                w_down: require_matrix(&mapped, &format!("blk.{i}.ffn_down.weight"))?,
            });
        }

        let d = tcfg.hidden_size as u64;
        let hd = tcfg.head_dim as u64;
        let q_dim = (tcfg.num_heads * tcfg.head_dim) as u64;
        let kv = (tcfg.num_kv_heads * tcfg.head_dim) as u64;
        let ffn = tcfg.intermediate_size as u64;
        if mapped.file.tensor("token_embd.weight").is_some() {
            validate_tensor(&mapped, "token_embd.weight", &[d, vocab_size as u64])?;
        }
        if last {
            validate_tensor(&mapped, "output_norm.weight", &[d])?;
        }
        if mapped.file.tensor("output.weight").is_some() {
            validate_tensor(&mapped, "output.weight", &[d, vocab_size as u64])?;
        }
        for i in range.clone() {
            for (suffix, dims) in [
                ("attn_q.weight", vec![d, q_dim]),
                ("attn_k.weight", vec![d, kv]),
                ("attn_v.weight", vec![d, kv]),
                ("attn_output.weight", vec![q_dim, d]),
                ("ffn_gate.weight", vec![d, ffn]),
                ("ffn_up.weight", vec![d, ffn]),
                ("ffn_down.weight", vec![ffn, d]),
                ("attn_norm.weight", vec![d]),
                ("ffn_norm.weight", vec![d]),
            ] {
                validate_tensor(&mapped, &format!("blk.{i}.{suffix}"), &dims)?;
            }
            for (suffix, dim) in [
                ("attn_q.bias", q_dim),
                ("attn_k.bias", kv),
                ("attn_v.bias", kv),
                ("attn_q_norm.weight", hd),
                ("attn_k_norm.weight", hd),
            ] {
                let name = format!("blk.{i}.{suffix}");
                if mapped.file.tensor(&name).is_some() {
                    validate_tensor(&mapped, &name, &[dim])?;
                }
            }
        }

        // Zero-copy Metal view over the entire read-only mmap region.
        let weights_buf = unsafe {
            ctx.wrap_nocopy_buffer(mapped.mmap.as_ptr(), mapped.mmap.page_aligned_len())
        }?;

        let mut stop_tokens = vec![tokenizer.eos_id];
        for special in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"] {
            if let Some(id) = tokenizer.token_id(special)
                && !stop_tokens.contains(&id)
            {
                stop_tokens.push(id);
            }
        }

        let rope_neox = matches!(tcfg.architecture.as_str(), "qwen2" | "qwen3");
        let cfg = DecodeModelConfig {
            vocab_size,
            hidden_size: tcfg.hidden_size,
            intermediate_size: tcfg.intermediate_size,
            num_layers: range.len(),
            num_heads: tcfg.num_heads,
            num_kv_heads: tcfg.num_kv_heads,
            head_dim: tcfg.head_dim,
            max_seq_len,
            rms_norm_eps: tcfg.rms_norm_eps,
            rope_theta: tcfg.rope_theta,
            rope_neox,
            swiglu_clamp: 0.0,
        };

        Ok(Self {
            weights_buf,
            mapped,
            tokenizer,
            cfg,
            emb_dtype,
            emb_offset,
            emb_row_bytes,
            layers,
            output_norm_off,
            lm_head,
            stop_tokens,
        })
    }

    pub fn forward_token(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        token_id: u32,
        pos: usize,
    ) -> Result<u32, String> {
        self.forward_token_inner(ctx, state, token_id, pos, true)
    }

    fn forward_token_inner(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, String> {
        let cfg = self.cfg;
        if pos >= cfg.max_seq_len {
            return Err(format!("pos {pos} exceeds max_seq_len {}", cfg.max_seq_len));
        }
        let tok_idx = token_id as usize;
        if tok_idx >= cfg.vocab_size {
            return Err(format!(
                "token_id {tok_idx} out of range (vocab_size={})",
                cfg.vocab_size
            ));
        }

        // 1. Dequantize one embedding row from the mmap file into unified memory `state.x`
        let row_start = self
            .emb_offset
            .ok_or("this stage has no input embeddings")?
            + tok_idx * self.emb_row_bytes;
        let row_bytes = self
            .mapped
            .mmap
            .as_slice()
            .get(row_start..row_start + self.emb_row_bytes)
            .ok_or_else(|| "embedding row out of file bounds".to_string())?;
        dequantize_row_to_f32(self.emb_dtype, row_bytes, state.x.as_f32_slice_mut())?;

        self.forward_hidden_inner(ctx, state, pos, compute_logits)
    }

    fn forward_hidden_inner(
        &self,
        ctx: &MetalContext,
        state: &mut DecodeState,
        pos: usize,
        compute_logits: bool,
    ) -> Result<u32, String> {
        let cfg = self.cfg;
        if pos >= cfg.max_seq_len {
            return Err("position exceeds context size".into());
        }
        let d = cfg.hidden_size;
        let q_d = cfg.q_dim();
        let kv_d = cfg.kv_dim();
        let hd = cfg.head_dim();
        let ffn = cfg.intermediate_size;
        let scale = 1.0 / (hd as f32).sqrt();
        // Encode local Transformer layers and, on the final stage, the LM head.
        ctx.batch_begin()?;
        let step_res: Result<(), String> = (|| {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                ctx.rmsnorm_with_config(
                    &state.x,
                    &self.weights_buf,
                    &mut state.x_norm,
                    RmsNormConfig {
                        n_rows: 1,
                        dim: d as u32,
                        eps: cfg.rms_norm_eps,
                        w_byte_offset: layer.attn_norm_off,
                    },
                )?;

                self.dispatch_proj(ctx, layer.wq, q_d, d, &state.x_norm, &mut state.q)?;
                self.dispatch_proj(ctx, layer.wk, kv_d, d, &state.x_norm, &mut state.k)?;
                self.dispatch_proj(ctx, layer.wv, kv_d, d, &state.x_norm, &mut state.v)?;

                if let Some(off) = layer.q_bias_off {
                    ctx.add_bias(&mut state.q, &self.weights_buf, off, q_d as u32)?;
                }
                if let Some(off) = layer.k_bias_off {
                    ctx.add_bias(&mut state.k, &self.weights_buf, off, kv_d as u32)?;
                }
                if let Some(off) = layer.v_bias_off {
                    ctx.add_bias(&mut state.v, &self.weights_buf, off, kv_d as u32)?;
                }
                if let Some(off) = layer.q_norm_off {
                    ctx.rmsnorm_heads(
                        &mut state.q,
                        &self.weights_buf,
                        off,
                        cfg.num_heads as u32,
                        hd as u32,
                        cfg.rms_norm_eps,
                    )?;
                }
                if let Some(off) = layer.k_norm_off {
                    ctx.rmsnorm_heads(
                        &mut state.k,
                        &self.weights_buf,
                        off,
                        cfg.num_kv_heads as u32,
                        hd as u32,
                        cfg.rms_norm_eps,
                    )?;
                }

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

                self.dispatch_proj(ctx, layer.wo, d, q_d, &state.attn_out, &mut state.proj_out)?;
                ctx.add_residual(&mut state.x, &state.proj_out, d as u32)?;

                ctx.rmsnorm_with_config(
                    &state.x,
                    &self.weights_buf,
                    &mut state.x_norm,
                    RmsNormConfig {
                        n_rows: 1,
                        dim: d as u32,
                        eps: cfg.rms_norm_eps,
                        w_byte_offset: layer.ffn_norm_off,
                    },
                )?;

                self.dispatch_proj(ctx, layer.w_gate, ffn, d, &state.x_norm, &mut state.gate)?;
                self.dispatch_proj(ctx, layer.w_up, ffn, d, &state.x_norm, &mut state.up)?;
                ctx.swiglu(
                    &state.gate,
                    &state.up,
                    &mut state.act,
                    ffn as u32,
                    cfg.swiglu_clamp,
                )?;
                self.dispatch_proj(ctx, layer.w_down, d, ffn, &state.act, &mut state.proj_out)?;
                ctx.add_residual(&mut state.x, &state.proj_out, d as u32)?;
            }

            if !compute_logits {
                return Ok(());
            }
            ctx.rmsnorm_with_config(
                &state.x,
                &self.weights_buf,
                &mut state.x_norm,
                RmsNormConfig {
                    n_rows: 1,
                    dim: d as u32,
                    eps: cfg.rms_norm_eps,
                    w_byte_offset: self
                        .output_norm_off
                        .ok_or("this stage has no output norm")?,
                },
            )?;

            self.dispatch_proj(
                ctx,
                self.lm_head.ok_or("this stage has no LM head")?,
                cfg.vocab_size,
                d,
                &state.x_norm,
                &mut state.logits,
            )?;
            Ok(())
        })();

        let commit_res = ctx.batch_commit_wait();
        step_res?;
        commit_res?;

        if !compute_logits {
            return Ok(0); // No next-token prediction is needed for intermediate prompt tokens.
        }
        let logits = state.logits.as_f32_slice();
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        Ok(best_id)
    }

    fn dispatch_proj(
        &self,
        ctx: &MetalContext,
        mat: MatrixRef,
        out_dim: usize,
        in_dim: usize,
        x: &MetalBuffer,
        y: &mut MetalBuffer,
    ) -> Result<(), String> {
        ctx.quant_gemv(
            mat.kind,
            QuantGemvConfig {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                w_byte_offset: mat.offset,
                warmup_iters: 0,
                bench_iters: 1,
            },
            &self.weights_buf,
            x,
            y,
        )?;
        Ok(())
    }

    /// Runs greedy prefill + autoregressive token generation, streaming decoded UTF-8 pieces
    /// to `on_piece`.
    pub fn generate_greedy<F>(
        &self,
        ctx: &MetalContext,
        prompt: &str,
        max_tokens: usize,
        on_piece: F,
    ) -> Result<(Vec<u32>, GenerateStats), String>
    where
        F: FnMut(&str),
    {
        self.generate_greedy_with_prefill(
            ctx,
            prompt,
            max_tokens,
            PrefillOptions::default(),
            on_piece,
        )
    }

    pub fn generate_greedy_with_prefill<F>(
        &self,
        ctx: &MetalContext,
        prompt: &str,
        max_tokens: usize,
        options: PrefillOptions,
        on_piece: F,
    ) -> Result<(Vec<u32>, GenerateStats), String>
    where
        F: FnMut(&str),
    {
        self.generate_with_options(
            ctx,
            prompt,
            max_tokens,
            options,
            SamplerConfig::greedy(),
            on_piece,
        )
    }

    pub fn generate_with_options<F>(
        &self,
        ctx: &MetalContext,
        prompt: &str,
        max_tokens: usize,
        options: PrefillOptions,
        sampler_cfg: SamplerConfig,
        on_piece: F,
    ) -> Result<(Vec<u32>, GenerateStats), String>
    where
        F: FnMut(&str),
    {
        let mut session = CachedDecodeSession::new(ctx, self)?;
        self.generate_with_session(
            ctx,
            &mut session,
            prompt,
            max_tokens,
            GenerateOptions {
                prefill: options,
                sampler: sampler_cfg,
            },
            on_piece,
        )
    }

    pub fn generate_with_session<F>(
        &self,
        ctx: &MetalContext,
        session: &mut CachedDecodeSession,
        prompt: &str,
        max_tokens: usize,
        req: GenerateOptions,
        mut on_piece: F,
    ) -> Result<(Vec<u32>, GenerateStats), String>
    where
        F: FnMut(&str),
    {
        let options = req.prefill;
        let sampler_cfg = req.sampler;
        options.validate()?;
        let mut prompt_ids = self.tokenizer.encode(prompt, true);
        if prompt_ids.is_empty() {
            prompt_ids.push(self.tokenizer.bos_id.unwrap_or(0));
        }
        if max_tokens > self.cfg.max_seq_len.saturating_sub(prompt_ids.len())
            || prompt_ids.len() > self.cfg.max_seq_len
        {
            return Err(format!(
                "prompt ({}) + max_tokens ({max_tokens}) exceeds max_seq_len ({})",
                prompt_ids.len(),
                self.cfg.max_seq_len
            ));
        }

        // Reuse longest common prefix already present in GPU KV cache (keep >= 1 suffix token
        // to compute fresh logits for the first generated token).
        let common = session
            .cached_tokens
            .iter()
            .zip(&prompt_ids)
            .take_while(|(a, b)| a == b)
            .count();
        let reuse = common.min(prompt_ids.len().saturating_sub(1));
        let suffix = &prompt_ids[reuse..];

        let mut sampler = Sampler::new(sampler_cfg);

        let t_prefill = Instant::now();
        let (mut next_tok, prefill_backend, prefill_scratch_bytes) =
            if options.batch_size > 1 && suffix.len() > 1 {
                let (_greedy, backend, bytes) =
                    self.prefill_batched(ctx, &mut session.state, suffix, reuse, options)?;
                let sampled = sampler.sample(session.state.logits.as_f32_slice());
                (sampled, Some(backend), bytes)
            } else {
                for (i, &tok) in suffix.iter().enumerate() {
                    let pos = reuse + i;
                    let _ = self.forward_token_inner(
                        ctx,
                        &mut session.state,
                        tok,
                        pos,
                        i + 1 == suffix.len(),
                    )?;
                }
                let sampled = sampler.sample(session.state.logits.as_f32_slice());
                (sampled, None, 0)
            };
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        session.cached_tokens.clear();
        session.cached_tokens.extend_from_slice(&prompt_ids);

        let mut decode_ms = 0.0;
        let mut decode_steps = 0;
        let mut generated = Vec::with_capacity(max_tokens);
        let mut pending_bytes: Vec<u8> = Vec::new();

        for step in 0..max_tokens {
            if self.stop_tokens.contains(&next_tok) {
                break;
            }
            generated.push(next_tok);
            pending_bytes.extend_from_slice(&self.tokenizer.decode_token_bytes(next_tok));
            if let Ok(valid) = std::str::from_utf8(&pending_bytes) {
                on_piece(valid);
                pending_bytes.clear();
            }

            if step + 1 == max_tokens {
                break;
            }
            let pos = prompt_ids.len() + step;
            let step_start = Instant::now();
            let _ = self.forward_token(ctx, &mut session.state, next_tok, pos)?;
            session.cached_tokens.push(next_tok);
            next_tok = sampler.sample(session.state.logits.as_f32_slice());
            decode_ms += step_start.elapsed().as_secs_f64() * 1000.0;
            decode_steps += 1;
        }
        if !pending_bytes.is_empty() {
            on_piece(&String::from_utf8_lossy(&pending_bytes));
        }

        let generated_tokens = generated.len();
        Ok((
            generated,
            GenerateStats {
                prompt_tokens: prompt_ids.len(),
                cached_prompt_tokens: reuse,
                generated_tokens,
                prefill_ms,
                prefill_backend,
                prefill_scratch_bytes,
                decode_steps,
                decode_ms,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roton_core::quant::{q4_0_gemv_cpu, q8_0_gemv_cpu, quantize_q4_0, quantize_q8_0};
    use std::io::Write;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        push_str(buf, key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&val.to_bits().to_le_bytes());
    }

    fn push_kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
        push_str(buf, key);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(val));
    }

    fn push_kv_str_array(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i.wrapping_mul(31).wrapping_add(seed * 17)) % 41) as f32 - 20.0;
                x * scale
            })
            .collect()
    }

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    // Turn each one-layer fixture into a three-layer model, then compare the complete
    // logit vector across multiple positions and fresh sessions. This exercises tied
    // embeddings, Qwen2 biases, Qwen3 QK norm and both RoPE layouts through a boundary.
    fn assert_stage_parity(ctx: &MetalContext, source: &Path) {
        use roton_core::gguf::MetadataValue;
        let original = MappedGguf::open(source).unwrap();
        let mut metadata = original.file.metadata.clone();
        let arch = original.file.architecture().unwrap();
        metadata.insert(format!("{arch}.block_count"), MetadataValue::U32(3));
        let mut tensors = original.file.tensors.clone();
        for tensor in &original.file.tensors {
            if tensor.name.starts_with("blk.0.") {
                for layer in [1, 2] {
                    let mut copy = tensor.clone();
                    copy.name = tensor.name.replacen("blk.0.", &format!("blk.{layer}."), 1);
                    tensors.push(copy);
                }
            }
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((tensors.len() as u64).to_le_bytes());
        bytes.extend((metadata.len() as u64).to_le_bytes());
        for (key, value) in metadata {
            match value {
                MetadataValue::U32(v) => push_kv_u32(&mut bytes, &key, v),
                MetadataValue::F32(v) => push_kv_f32(&mut bytes, &key, v),
                MetadataValue::Bool(v) => push_kv_bool(&mut bytes, &key, v),
                MetadataValue::String(v) => push_kv_str(&mut bytes, &key, &v),
                MetadataValue::StringArray(v) => push_kv_str_array(&mut bytes, &key, &v),
                other => panic!("unexpected fixture metadata {other:?}"),
            }
        }
        let mut data = Vec::new();
        for t in tensors {
            push_str(&mut bytes, &t.name);
            bytes.extend((t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(t.dtype.to_u32().to_le_bytes());
            bytes.extend((data.len() as u64).to_le_bytes());
            let name = t
                .name
                .replacen("blk.1.", "blk.0.", 1)
                .replacen("blk.2.", "blk.0.", 1);
            data.extend(original.tensor_bytes(&name).unwrap());
            data.resize(data.len().div_ceil(32) * 32, 0);
        }
        bytes.resize(bytes.len().div_ceil(32) * 32, 0);
        bytes.extend(data);
        let path = source.with_extension("three-layer.gguf");
        std::fs::write(&path, bytes).unwrap();
        let full = GgufRunner::load(ctx, &path, 8).unwrap();
        let mut first = GgufStage::load(ctx, &path, 8, 0..1).unwrap();
        let mut last = GgufStage::load(ctx, &path, 8, 1..3).unwrap();
        let mut middle = GgufStage::load(ctx, &path, 8, 1..2).unwrap();
        let mut tail = GgufStage::load(ctx, &path, 8, 2..3).unwrap();
        assert!(GgufStage::load(ctx, &path, 8, 1..4).is_err());
        assert_eq!(first.config().num_layers, 1);
        assert_eq!(last.config().num_layers, 2);
        assert!(first.weight_bytes() < full.mapped.mmap.len());
        assert!(last.weight_bytes() < full.mapped.mmap.len());
        assert_eq!(first.kv_bytes(), 2 * 8 * full.cfg.kv_dim() * 4);
        assert!(first.forward(ctx, Some(1), None, 1, true).is_err());
        assert!(last.forward(ctx, None, Some(&[0.0]), 0, true).is_err());
        for ids in [[1, 2, 3, 2], [3, 1, 2, 1]] {
            first.reset();
            last.reset();
            middle.reset();
            tail.reset();
            let mut reference = DecodeState::new(ctx, full.cfg).unwrap();
            for (pos, token) in ids.into_iter().enumerate() {
                let expected = full.forward_token(ctx, &mut reference, token, pos).unwrap();
                assert_eq!(
                    first.forward(ctx, Some(token), None, pos, true).unwrap(),
                    None
                );
                assert_eq!(
                    last.forward(ctx, None, Some(first.hidden()), pos, true)
                        .unwrap(),
                    Some(expected)
                );
                assert_eq!(
                    middle
                        .forward(ctx, None, Some(first.hidden()), pos, true)
                        .unwrap(),
                    None
                );
                assert_eq!(
                    tail.forward(ctx, None, Some(middle.hidden()), pos, true)
                        .unwrap(),
                    Some(expected)
                );
                assert_eq!(tail.logits(), last.logits());
                for (a, b) in last.logits().iter().zip(reference.logits.as_f32_slice()) {
                    assert!(
                        (a - b).abs() < 1e-5,
                        "{arch}: split logits differ: {a} vs {b}"
                    );
                }
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn synthetic_smollm2_style_gguf_runner_matches_cpu_end_to_end() {
        // Synthetic Llama GGUF matching SmolLM2-135M-Instruct conventions:
        // - `general.architecture = "llama"`, `tokenizer.ggml.model = "gpt2"`, tied `token_embd.weight`
        // - Non-256-multiple hidden_size = 96 (like SmolLM2's 576: multiple of 32, not 256!)
        // - GQA: 3 query heads, 1 KV head (ratio 3:1, matching SmolLM2's 9:3!)
        let vocab_size = 32usize;
        let hidden = 96usize;
        let ffn = 128usize;
        let num_heads = 3usize;
        let num_kv_heads = 1usize;
        let head_dim = hidden / num_heads; // 32
        let kv_dim = num_kv_heads * head_dim; // 32
        let eps = 1e-5f32;
        let theta = 100000.0f32;

        // Build vocab containing ASCII bytes needed for "hi" plus EOS at id 0
        let mut vocab: Vec<String> = (0..vocab_size).map(|i| format!("t{i}")).collect();
        vocab[0] = "<|im_end|>".to_string();
        vocab[1] = "h".to_string();
        vocab[2] = "i".to_string();
        vocab[3] = "hi".to_string();
        let merges = vec!["h i".to_string()];

        // Build tensor payloads (aligned to 32 bytes each)
        let emb_f32 = det_vec(vocab_size * hidden, 3, 0.04);
        let emb_q8 = quantize_q8_0(&emb_f32);
        let attn_norm = det_vec(hidden, 11, 0.01)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let wq = quantize_q4_0(&det_vec(hidden * hidden, 12, 0.03));
        let wk = quantize_q4_0(&det_vec(kv_dim * hidden, 13, 0.03));
        let wv = quantize_q4_0(&det_vec(kv_dim * hidden, 14, 0.03));
        let wo = quantize_q4_0(&det_vec(hidden * hidden, 15, 0.03));
        let ffn_norm = det_vec(hidden, 16, 0.01)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>();
        let wg = quantize_q4_0(&det_vec(ffn * hidden, 17, 0.03));
        let wu = quantize_q4_0(&det_vec(ffn * hidden, 18, 0.03));
        let wd = quantize_q4_0(&det_vec(hidden * ffn, 19, 0.03));
        let out_norm = vec![1.0f32; hidden];

        let tensor_specs: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![hidden as u64, vocab_size as u64],
                GgmlType::Q8_0,
                emb_q8.clone(),
            ),
            (
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                f32_to_le_bytes(&attn_norm),
            ),
            (
                "blk.0.attn_q.weight",
                vec![hidden as u64, hidden as u64],
                GgmlType::Q4_0,
                wq.clone(),
            ),
            (
                "blk.0.attn_k.weight",
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q4_0,
                wk.clone(),
            ),
            (
                "blk.0.attn_v.weight",
                vec![hidden as u64, kv_dim as u64],
                GgmlType::Q4_0,
                wv.clone(),
            ),
            (
                "blk.0.attn_output.weight",
                vec![hidden as u64, hidden as u64],
                GgmlType::Q4_0,
                wo.clone(),
            ),
            (
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                f32_to_le_bytes(&ffn_norm),
            ),
            (
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, ffn as u64],
                GgmlType::Q4_0,
                wg.clone(),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![hidden as u64, ffn as u64],
                GgmlType::Q4_0,
                wu.clone(),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![ffn as u64, hidden as u64],
                GgmlType::Q4_0,
                wd.clone(),
            ),
            (
                "output_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                f32_to_le_bytes(&out_norm),
            ),
        ];

        // Serialize GGUF v3 file
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
        buf.extend_from_slice(&13u64.to_le_bytes()); // 13 KV entries

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_u32(&mut buf, "llama.embedding_length", hidden as u32);
        push_kv_u32(&mut buf, "llama.block_count", 1);
        push_kv_u32(&mut buf, "llama.attention.head_count", num_heads as u32);
        push_kv_u32(
            &mut buf,
            "llama.attention.head_count_kv",
            num_kv_heads as u32,
        );
        push_kv_u32(&mut buf, "llama.feed_forward_length", ffn as u32);
        push_kv_f32(&mut buf, "llama.attention.layer_norm_rms_epsilon", eps);
        push_kv_f32(&mut buf, "llama.rope.freq_base", theta);
        push_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
        push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab);
        push_kv_str_array(&mut buf, "tokenizer.ggml.merges", &merges);
        push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 0);
        push_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", false);

        let mut data = Vec::new();
        for (name, dims, dtype, payload) in &tensor_specs {
            let off = data.len() as u64;
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&dtype.to_u32().to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());

            data.extend_from_slice(payload);
            let pad = (32 - (data.len() % 32)) % 32;
            data.resize(data.len() + pad, 0);
        }
        let hdr_pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + hdr_pad, 0);
        buf.extend_from_slice(&data);

        let path =
            std::env::temp_dir().join(format!("roton_smollm2_test_{}.gguf", std::process::id()));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&buf).unwrap();
        }

        let ctx = MetalContext::new().expect("MetalContext");
        let runner = GgufRunner::load(&ctx, &path, 32).expect("load synthetic SmolLM2 GGUF");
        assert_eq!(runner.cfg.hidden_size, hidden);
        assert_eq!(runner.cfg.vocab_size, vocab_size);

        let mut streamed = String::new();
        let (gpu_tokens, stats) = runner
            .generate_greedy(&ctx, "hi", 3, |piece| streamed.push_str(piece))
            .expect("generate_greedy");
        assert_eq!(stats.prompt_tokens, 1); // "h"+"i" merged into token 3 ("hi")
        assert!(!gpu_tokens.is_empty());

        // CPU reference pass for token 3 ("hi") -> 3 greedy steps
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
            let inv = 1.0 / (ms + eps).sqrt();
            x.iter().zip(w).map(|(a, b)| a * inv * b).collect()
        };
        let rope_interleaved = |x: &mut [f32], nh: usize, pos: usize| {
            let half = head_dim / 2;
            for h in 0..nh {
                for j in 0..half {
                    let freq = theta.powf(-2.0 * (j as f32) / (head_dim as f32));
                    let ang = (pos as f32) * freq;
                    let (c, s) = (ang.cos(), ang.sin());
                    let v0 = x[h * head_dim + j * 2];
                    let v1 = x[h * head_dim + j * 2 + 1];
                    x[h * head_dim + j * 2] = v0 * c - v1 * s;
                    x[h * head_dim + j * 2 + 1] = v0 * s + v1 * c;
                }
            }
        };

        let emb_row_bytes = GgmlType::Q8_0.tensor_bytes(hidden as u64).unwrap() as usize;
        let mut kc = vec![0.0f32; 32 * kv_dim];
        let mut vc = vec![0.0f32; 32 * kv_dim];
        let mut tok = 3u32;
        let mut cpu_tokens = Vec::new();
        let scale = 1.0 / (head_dim as f32).sqrt();

        for step in 0..3 {
            let mut x = vec![0.0f32; hidden];
            let r0 = (tok as usize) * emb_row_bytes;
            dequantize_row_to_f32(GgmlType::Q8_0, &emb_q8[r0..r0 + emb_row_bytes], &mut x).unwrap();

            let xn = rms(&x, &attn_norm);
            let mut q = q4_0_gemv_cpu(&wq, &xn, hidden, hidden);
            let mut k = q4_0_gemv_cpu(&wk, &xn, kv_dim, hidden);
            let v = q4_0_gemv_cpu(&wv, &xn, kv_dim, hidden);
            rope_interleaved(&mut q, num_heads, step);
            rope_interleaved(&mut k, num_kv_heads, step);
            kc[step * kv_dim..(step + 1) * kv_dim].copy_from_slice(&k);
            vc[step * kv_dim..(step + 1) * kv_dim].copy_from_slice(&v);

            let mut attn = vec![0.0f32; hidden];
            let seq = step + 1;
            for h in 0..num_heads {
                let mut scores = vec![0.0f32; seq];
                let mut m = f32::NEG_INFINITY;
                for (t, sc) in scores.iter_mut().enumerate() {
                    let mut dot = 0.0f32;
                    for j in 0..head_dim {
                        dot += q[h * head_dim + j] * kc[t * kv_dim + j];
                    }
                    *sc = dot * scale;
                    m = m.max(*sc);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let denom: f32 = exps.iter().sum();
                for (t, &wt) in exps.iter().enumerate() {
                    let p = wt / denom;
                    for j in 0..head_dim {
                        attn[h * head_dim + j] += p * vc[t * kv_dim + j];
                    }
                }
            }
            let o = q4_0_gemv_cpu(&wo, &attn, hidden, hidden);
            for (xi, oi) in x.iter_mut().zip(&o) {
                *xi += oi;
            }

            let xn2 = rms(&x, &ffn_norm);
            let gate = q4_0_gemv_cpu(&wg, &xn2, ffn, hidden);
            let up = q4_0_gemv_cpu(&wu, &xn2, ffn, hidden);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let down = q4_0_gemv_cpu(&wd, &act, hidden, ffn);
            for (xi, di) in x.iter_mut().zip(&down) {
                *xi += di;
            }

            let xfin = rms(&x, &out_norm);
            let logits = q8_0_gemv_cpu(&emb_q8, &xfin, vocab_size, hidden);
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            if next == 0 {
                break;
            }
            cpu_tokens.push(next);
            tok = next;
        }

        assert_eq!(gpu_tokens, cpu_tokens);
        assert_eq!(streamed, runner.tokenizer.decode(&cpu_tokens));

        assert!(validate_tensor(&runner.mapped, "token_embd.weight", &[1, 1]).is_err());
        let ids = runner.tokenizer.encode("hi hi", true);
        assert!(ids.len() > 1);
        let mut full = DecodeState::new(&ctx, runner.cfg).unwrap();
        let mut fast = DecodeState::new(&ctx, runner.cfg).unwrap();
        for (pos, &id) in ids.iter().enumerate() {
            let expected = runner.forward_token(&ctx, &mut full, id, pos).unwrap();
            let last = pos + 1 == ids.len();
            let actual = runner
                .forward_token_inner(&ctx, &mut fast, id, pos, last)
                .unwrap();
            if last {
                assert_eq!(actual, expected);
                assert_eq!(fast.logits.as_f32_slice(), full.logits.as_f32_slice());
            }
            for (a, b) in fast.k_caches.iter().zip(&full.k_caches) {
                let used = (pos + 1) * runner.cfg.kv_dim();
                assert_eq!(&a.as_f32_slice()[..used], &b.as_f32_slice()[..used]);
            }
        }
        let (_, one_stats) = runner.generate_greedy(&ctx, "hi", 1, |_| {}).unwrap();
        assert_eq!(one_stats.decode_steps, 0);
        assert_eq!(one_stats.decode_tok_s(), 0.0);

        // Full-model checks: causal multi-token prefill, nonzero chunk starts,
        // short tails and subsequent decode, on both available GEMM backends.
        let ids = [3, 1, 2, 3, 2, 1, 3];
        let mut runner = runner;
        for neox in [false, true] {
            runner.cfg.rope_neox = neox;
            let mut reference = DecodeState::new(&ctx, runner.cfg).unwrap();
            let mut expected = 0;
            for (pos, &tok) in ids.iter().enumerate() {
                expected = runner
                    .forward_token(&ctx, &mut reference, tok, pos)
                    .unwrap();
            }
            let mut backends = vec![crate::BackendPath::Metal3Simdgroup];
            if unsafe { crate::ffi::roton_has_mpp(ctx.raw) != 0 } {
                backends.push(crate::BackendPath::Metal4Mpp);
            }
            for backend in backends {
                for batch_size in [2, 3, 7, 64] {
                    let mut state = DecodeState::new(&ctx, runner.cfg).unwrap();
                    let (got, _, _) = runner
                        .prefill_batched(
                            &ctx,
                            &mut state,
                            &ids,
                            0,
                            PrefillOptions {
                                batch_size,
                                backend: Some(backend),
                            },
                        )
                        .unwrap();
                    assert_eq!(got, expected, "{backend} batch {batch_size}");
                    let close = |a: &[f32], b: &[f32]| {
                        let max_err = a
                            .iter()
                            .zip(b)
                            .map(|(x, y)| (x - y).abs())
                            .fold(0.0f32, f32::max);
                        let relative_l2 =
                            (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>()
                                / b.iter().map(|v| v * v).sum::<f32>().max(1e-12))
                            .sqrt();
                        // FP16 staging changes rounding; bound the whole-vector error.
                        assert!(
                            relative_l2 < 0.003 && max_err < 0.02,
                            "{backend} batch={batch_size} neox={neox}: max={max_err} relative_l2={relative_l2}"
                        );
                    };
                    close(state.logits.as_f32_slice(), reference.logits.as_f32_slice());
                    let used = ids.len() * runner.cfg.kv_dim();
                    close(
                        &state.k_caches[0].as_f32_slice()[..used],
                        &reference.k_caches[0].as_f32_slice()[..used],
                    );
                    close(
                        &state.v_caches[0].as_f32_slice()[..used],
                        &reference.v_caches[0].as_f32_slice()[..used],
                    );
                    // Chunk size must not let a later token influence the first one.
                    let mut first = DecodeState::new(&ctx, runner.cfg).unwrap();
                    runner.forward_token(&ctx, &mut first, ids[0], 0).unwrap();
                    close(
                        &state.k_caches[0].as_f32_slice()[..kv_dim],
                        &first.k_caches[0].as_f32_slice()[..kv_dim],
                    );
                    let mut sequential = DecodeState::new(&ctx, runner.cfg).unwrap();
                    for (pos, &tok) in ids.iter().enumerate() {
                        runner
                            .forward_token(&ctx, &mut sequential, tok, pos)
                            .unwrap();
                    }
                    let a = runner
                        .forward_token(&ctx, &mut state, got, ids.len())
                        .unwrap();
                    let b = runner
                        .forward_token(&ctx, &mut sequential, expected, ids.len())
                        .unwrap();
                    assert_eq!(a, b);
                    close(
                        state.logits.as_f32_slice(),
                        sequential.logits.as_f32_slice(),
                    );
                }
            }
        }
        assert_stage_parity(&ctx, &path);
        drop(runner);
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(file.metadata().unwrap().len() - 1).unwrap();
        assert!(GgufRunner::load(&ctx, &path, 32).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn synthetic_qwen2_and_qwen3_sequential_and_batched_prefill_parity() {
        let ctx = MetalContext::new().expect("MetalContext");

        // Test 1: Qwen2 / Qwen2.5 (NeoX RoPE + Q/K/V biases)
        // Test 2: Qwen3 (NeoX RoPE + explicit head_dim where q_dim > hidden_size + QK-Norm)
        for &(arch, with_bias, with_qknorm, head_dim) in &[
            ("qwen2", true, false, 32usize),
            ("qwen3", false, true, 64usize),
        ] {
            let vocab_size = 32usize;
            let hidden = 96usize;
            let num_heads = 3usize;
            let num_kv_heads = 1usize;
            let q_dim = num_heads * head_dim; // 96 for qwen2, 192 (> hidden!) for qwen3
            let kv_dim = num_kv_heads * head_dim;
            let ffn = 128usize;
            let eps = 1e-6f32;
            let theta = 1_000_000.0f32;

            let mut vocab: Vec<String> = (0..vocab_size).map(|i| format!("t{i}")).collect();
            vocab[0] = "<|im_end|>".to_string();
            vocab[1] = "a".to_string();
            vocab[2] = "b".to_string();
            vocab[3] = "c".to_string();
            vocab[4] = "d".to_string();

            let emb_q8 = quantize_q8_0(&det_vec(vocab_size * hidden, 21, 0.04));
            let attn_norm: Vec<f32> = det_vec(hidden, 22, 0.01)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let wq = quantize_q4_0(&det_vec(q_dim * hidden, 23, 0.03));
            let wk = quantize_q4_0(&det_vec(kv_dim * hidden, 24, 0.03));
            let wv = quantize_q4_0(&det_vec(kv_dim * hidden, 25, 0.03));
            let wo = quantize_q4_0(&det_vec(hidden * q_dim, 26, 0.03));
            let ffn_norm: Vec<f32> = det_vec(hidden, 27, 0.01)
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let wg = quantize_q4_0(&det_vec(ffn * hidden, 28, 0.03));
            let wu = quantize_q4_0(&det_vec(ffn * hidden, 29, 0.03));
            let wd = quantize_q4_0(&det_vec(hidden * ffn, 30, 0.03));
            let out_norm = vec![1.0f32; hidden];

            let mut tensor_specs: Vec<(&str, Vec<u64>, GgmlType, Vec<u8>)> = vec![
                (
                    "token_embd.weight",
                    vec![hidden as u64, vocab_size as u64],
                    GgmlType::Q8_0,
                    emb_q8,
                ),
                (
                    "blk.0.attn_norm.weight",
                    vec![hidden as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&attn_norm),
                ),
                (
                    "blk.0.attn_q.weight",
                    vec![hidden as u64, q_dim as u64],
                    GgmlType::Q4_0,
                    wq,
                ),
                (
                    "blk.0.attn_k.weight",
                    vec![hidden as u64, kv_dim as u64],
                    GgmlType::Q4_0,
                    wk,
                ),
                (
                    "blk.0.attn_v.weight",
                    vec![hidden as u64, kv_dim as u64],
                    GgmlType::Q4_0,
                    wv,
                ),
                (
                    "blk.0.attn_output.weight",
                    vec![q_dim as u64, hidden as u64],
                    GgmlType::Q4_0,
                    wo,
                ),
                (
                    "blk.0.ffn_norm.weight",
                    vec![hidden as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&ffn_norm),
                ),
                (
                    "blk.0.ffn_gate.weight",
                    vec![hidden as u64, ffn as u64],
                    GgmlType::Q4_0,
                    wg,
                ),
                (
                    "blk.0.ffn_up.weight",
                    vec![hidden as u64, ffn as u64],
                    GgmlType::Q4_0,
                    wu,
                ),
                (
                    "blk.0.ffn_down.weight",
                    vec![ffn as u64, hidden as u64],
                    GgmlType::Q4_0,
                    wd,
                ),
                (
                    "output_norm.weight",
                    vec![hidden as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&out_norm),
                ),
            ];
            if with_bias {
                let bq = det_vec(q_dim, 31, 0.05);
                let bk = det_vec(kv_dim, 32, 0.05);
                let bv = det_vec(kv_dim, 33, 0.05);
                tensor_specs.push((
                    "blk.0.attn_q.bias",
                    vec![q_dim as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&bq),
                ));
                tensor_specs.push((
                    "blk.0.attn_k.bias",
                    vec![kv_dim as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&bk),
                ));
                tensor_specs.push((
                    "blk.0.attn_v.bias",
                    vec![kv_dim as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&bv),
                ));
            }
            if with_qknorm {
                let qn: Vec<f32> = det_vec(head_dim, 34, 0.02)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect();
                let kn: Vec<f32> = det_vec(head_dim, 35, 0.02)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect();
                tensor_specs.push((
                    "blk.0.attn_q_norm.weight",
                    vec![head_dim as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&qn),
                ));
                tensor_specs.push((
                    "blk.0.attn_k_norm.weight",
                    vec![head_dim as u64],
                    GgmlType::F32,
                    f32_to_le_bytes(&kn),
                ));
            }

            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
            buf.extend_from_slice(&14u64.to_le_bytes());

            push_kv_str(&mut buf, "general.architecture", arch);
            push_kv_u32(&mut buf, &format!("{arch}.embedding_length"), hidden as u32);
            push_kv_u32(&mut buf, &format!("{arch}.block_count"), 1);
            push_kv_u32(
                &mut buf,
                &format!("{arch}.attention.head_count"),
                num_heads as u32,
            );
            push_kv_u32(
                &mut buf,
                &format!("{arch}.attention.head_count_kv"),
                num_kv_heads as u32,
            );
            push_kv_u32(
                &mut buf,
                &format!("{arch}.attention.key_length"),
                head_dim as u32,
            );
            push_kv_u32(&mut buf, &format!("{arch}.feed_forward_length"), ffn as u32);
            push_kv_f32(
                &mut buf,
                &format!("{arch}.attention.layer_norm_rms_epsilon"),
                eps,
            );
            push_kv_f32(&mut buf, &format!("{arch}.rope.freq_base"), theta);
            push_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
            push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &vocab);
            push_kv_str_array(&mut buf, "tokenizer.ggml.merges", &[]);
            push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 0);
            push_kv_bool(&mut buf, "tokenizer.ggml.add_bos_token", false);

            let mut data = Vec::new();
            for (name, dims, dtype, payload) in &tensor_specs {
                let off = data.len() as u64;
                push_str(&mut buf, name);
                buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    buf.extend_from_slice(&d.to_le_bytes());
                }
                buf.extend_from_slice(&dtype.to_u32().to_le_bytes());
                buf.extend_from_slice(&off.to_le_bytes());
                data.extend_from_slice(payload);
                let pad = (32 - (data.len() % 32)) % 32;
                data.resize(data.len() + pad, 0);
            }
            let hdr_pad = (32 - (buf.len() % 32)) % 32;
            buf.resize(buf.len() + hdr_pad, 0);
            buf.extend_from_slice(&data);

            let path =
                std::env::temp_dir().join(format!("roton_{arch}_test_{}.gguf", std::process::id()));
            {
                let mut f = std::fs::File::create(&path).unwrap();
                f.write_all(&buf).unwrap();
            }

            let runner = GgufRunner::load(&ctx, &path, 32).expect("load synthetic qwen GGUF");
            assert!(runner.cfg.rope_neox);
            assert_eq!(runner.cfg.head_dim(), head_dim);
            assert_eq!(runner.cfg.q_dim(), q_dim);

            let (seq_ids, _) = runner
                .generate_greedy_with_prefill(
                    &ctx,
                    "abcd",
                    4,
                    PrefillOptions {
                        batch_size: 1,
                        backend: None,
                    },
                    |_| {},
                )
                .unwrap();

            let (batched_ids, stats) = runner
                .generate_greedy_with_prefill(
                    &ctx,
                    "abcd",
                    4,
                    PrefillOptions {
                        batch_size: 4,
                        backend: None,
                    },
                    |_| {},
                )
                .unwrap();

            assert_eq!(
                seq_ids, batched_ids,
                "{arch}: batched prefill diverged from sequential"
            );
            assert!(stats.prefill_backend.is_some());

            // Verify KV prefix reuse across two turns matches cold prefill token-for-token
            let mut session = CachedDecodeSession::new(&ctx, &runner).unwrap();
            let _ = runner
                .generate_with_session(
                    &ctx,
                    &mut session,
                    "ab",
                    1,
                    GenerateOptions {
                        prefill: PrefillOptions {
                            batch_size: 4,
                            backend: None,
                        },
                        sampler: SamplerConfig::greedy(),
                    },
                    |_| {},
                )
                .unwrap();
            let (warm_ids, warm_stats) = runner
                .generate_with_session(
                    &ctx,
                    &mut session,
                    "abcd",
                    4,
                    GenerateOptions {
                        prefill: PrefillOptions {
                            batch_size: 4,
                            backend: None,
                        },
                        sampler: SamplerConfig::greedy(),
                    },
                    |_| {},
                )
                .unwrap();
            assert_eq!(warm_stats.cached_prompt_tokens, 2);
            assert_eq!(
                warm_ids, batched_ids,
                "{arch}: KV prefix reuse diverged from cold prefill"
            );

            assert_stage_parity(&ctx, &path);
            drop(runner);
            let _ = std::fs::remove_file(&path);
        }
    }
}
