use super::*;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::atomic::{AtomicU64, Ordering};

/// A contiguous set of layers with only local weights and local KV caches resident.
/// Input/output tensors are owned by the first/last stage respectively.
pub struct GgufStage {
    runner: GgufRunner,
    state: DecodeState,
    range: Range<usize>,
    next_pos: usize,
}

impl GgufStage {
    pub fn load(
        ctx: &MetalContext,
        path: &Path,
        max_seq_len: usize,
        range: Range<usize>,
    ) -> Result<Self, String> {
        let runner = GgufRunner::load_layers(ctx, path, max_seq_len, Some(range.clone()))?;
        let state = DecodeState::new(ctx, runner.cfg)?;
        Ok(Self {
            runner,
            state,
            range,
            next_pos: 0,
        })
    }

    pub fn config(&self) -> DecodeModelConfig {
        self.runner.cfg
    }
    pub fn weight_bytes(&self) -> usize {
        self.runner.mapped.mmap.len()
    }
    pub fn kv_bytes(&self) -> usize {
        self.state
            .k_caches
            .iter()
            .chain(&self.state.v_caches)
            .map(MetalBuffer::len)
            .sum()
    }
    pub fn is_first(&self) -> bool {
        self.range.start == 0
    }
    pub fn is_last(&self) -> bool {
        self.runner.lm_head.is_some()
    }

    /// A new connection starts from position zero; every subsequent position is rewritten
    /// before attention can read it, so old KV entries do not need to be cleared.
    pub fn reset(&mut self) {
        self.next_pos = 0;
    }

    /// Exactly one of token/hidden is accepted, according to this stage's role.
    /// Returns a greedy token only on the last stage when logits were requested.
    pub fn forward(
        &mut self,
        ctx: &MetalContext,
        token: Option<u32>,
        hidden: Option<&[f32]>,
        pos: usize,
        compute_logits: bool,
    ) -> Result<Option<u32>, String> {
        if pos != self.next_pos {
            return Err(format!("expected position {}, got {pos}", self.next_pos));
        }
        let logits = compute_logits && self.is_last();
        let next = if self.is_first() {
            if hidden.is_some() {
                return Err("first stage requires a token, not hidden states".into());
            }
            self.runner.forward_token_inner(
                ctx,
                &mut self.state,
                token.ok_or("missing token")?,
                pos,
                logits,
            )?
        } else {
            if token.is_some() {
                return Err("non-first stage requires hidden states".into());
            }
            let hidden = hidden.ok_or("missing hidden states")?;
            if hidden.len() != self.runner.cfg.hidden_size || hidden.iter().any(|x| !x.is_finite())
            {
                return Err("invalid hidden state dimensions or non-finite values".into());
            }
            self.state.x.copy_from_f32(hidden);
            self.runner
                .forward_hidden_inner(ctx, &mut self.state, pos, logits)?
        };
        self.next_pos += 1;
        Ok(logits.then_some(next))
    }

    pub fn hidden(&self) -> &[f32] {
        self.state.x.as_f32_slice()
    }

    #[cfg(test)]
    pub(super) fn logits(&self) -> &[f32] {
        self.state.logits.as_f32_slice()
    }
}

/// Internal packed tensor backing, not an exported GGUF. Metadata stays in memory.
/// Unlink after mmap so success, disconnects and process exit leave no shard files.
pub(super) fn compact_weights(
    source: MappedGguf,
    range: Range<usize>,
    first: bool,
    last: bool,
) -> Result<MappedGguf, String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let tied = source.file.tensor("output.weight").is_none();
    let mut file = source.file.clone();
    file.data_offset = 0;
    file.alignment = 32;
    file.tensors.retain(|t| {
        if let Some(id) = t
            .name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok())
        {
            range.contains(&id)
        } else {
            (t.name == "token_embd.weight" && (first || (last && tied)))
                || (last && matches!(t.name.as_str(), "output_norm.weight" | "output.weight"))
        }
    });
    let path = std::env::temp_dir().join(format!(
        "roton-stage-{}-{}.weights",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let out: File = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<MappedGguf, String> {
        let mut out = BufWriter::new(out);
        let mut offset = 0u64;
        for tensor in &mut file.tensors {
            let data = source
                .tensor_bytes(&tensor.name)
                .ok_or_else(|| format!("invalid tensor bounds: {}", tensor.name))?;
            tensor.offset = offset;
            out.write_all(data).map_err(|e| e.to_string())?;
            let pad = (32 - data.len() % 32) % 32;
            out.write_all(&[0u8; 32][..pad])
                .map_err(|e| e.to_string())?;
            offset = offset
                .checked_add(data.len() as u64)
                .and_then(|n| n.checked_add(pad as u64))
                .ok_or("weight size overflow")?;
        }
        out.flush().map_err(|e| e.to_string())?;
        let mmap = roton_core::mmap::MmapFile::open(&path).map_err(|e| e.to_string())?;
        Ok(MappedGguf { file, mmap })
    })();
    let cleanup = std::fs::remove_file(&path);
    let mapped = result?;
    cleanup.map_err(|e| format!("cannot unlink temporary weights: {e}"))?;
    Ok(mapped)
}
