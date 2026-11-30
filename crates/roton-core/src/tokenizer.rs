use std::collections::HashMap;

use crate::gguf::GgufFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// GPT-2 / Qwen2 / Qwen3 / Llama-3 byte-level BPE with explicit merge ranks.
    ByteBpe,
    /// SentencePiece BPE/Unigram using `▁` space marker and token scores.
    SentencePiece,
}

/// Zero-dependency tokenizer hydrated directly from GGUF metadata.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    scores: Vec<f32>,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub add_bos: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c_u32) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c_u32).expect("valid unicode scalar");
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_slice())
            .ok_or_else(|| "GGUF missing tokenizer.ggml.tokens".to_string())?
            .to_vec();

        let model_type = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");

        let merges_raw = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_slice());

        let kind = if model_type == "gpt2" || merges_raw.is_some() {
            TokenizerKind::ByteBpe
        } else {
            TokenizerKind::SentencePiece
        };

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }

        let mut merges = HashMap::new();
        if let Some(m_list) = merges_raw {
            merges.reserve(m_list.len());
            for (rank, line) in m_list.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let scores = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_f32_slice())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![0.0; vocab.len()]);

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
            .unwrap_or(2);
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(kind == TokenizerKind::SentencePiece);

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        Ok(Self {
            kind,
            vocab,
            token_to_id,
            merges,
            scores,
            bos_id,
            eos_id,
            add_bos,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Construct a lightweight tokenizer in tests without a full GGUF file.
    pub fn new_byte_bpe(vocab: Vec<String>, merge_pairs: &[(&str, &str)], eos_id: u32) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut merges = HashMap::with_capacity(merge_pairs.len());
        for (rank, &(a, b)) in merge_pairs.iter().enumerate() {
            merges.insert((a.to_string(), b.to_string()), rank);
        }
        let scores = vec![0.0; vocab.len()];
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Self {
            kind: TokenizerKind::ByteBpe,
            vocab,
            token_to_id,
            merges,
            scores,
            bos_id: None,
            eos_id,
            add_bos: false,
            byte_to_char,
            char_to_byte,
        }
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.token_to_id.get(piece).copied()
    }

    pub fn encode(&self, text: &str, include_bos: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if include_bos
            && self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }
        if text.is_empty() {
            return ids;
        }
        match self.kind {
            TokenizerKind::ByteBpe => self.encode_byte_bpe(text, &mut ids),
            TokenizerKind::SentencePiece => self.encode_sentencepiece(text, &mut ids),
        }
        ids
    }

    pub fn format_chat_prompt(
        &self,
        system: Option<&str>,
        history: &[(String, String)],
        user_msg: &str,
    ) -> String {
        if self.token_to_id.contains_key("<|im_start|>")
            && self.token_to_id.contains_key("<|im_end|>")
        {
            let mut out = String::new();
            if let Some(sys) = system
                && !sys.is_empty()
            {
                out.push_str(
                    "<|im_start|>system
",
                );
                out.push_str(sys);
                out.push_str(
                    "<|im_end|>
",
                );
            }
            for (u, a) in history {
                out.push_str(
                    "<|im_start|>user
",
                );
                out.push_str(u);
                out.push_str(
                    "<|im_end|>
<|im_start|>assistant
",
                );
                out.push_str(a);
                out.push_str(
                    "<|im_end|>
",
                );
            }
            out.push_str(
                "<|im_start|>user
",
            );
            out.push_str(user_msg);
            out.push_str(
                "<|im_end|>
<|im_start|>assistant
",
            );
            return out;
        }
        if self.token_to_id.contains_key("<|start_header_id|>")
            && self.token_to_id.contains_key("<|eot_id|>")
        {
            let mut out = String::new();
            if let Some(sys) = system
                && !sys.is_empty()
            {
                out.push_str(
                    "<|start_header_id|>system<|end_header_id|>

",
                );
                out.push_str(sys);
                out.push_str("<|eot_id|>");
            }
            for (u, a) in history {
                out.push_str(
                    "<|start_header_id|>user<|end_header_id|>

",
                );
                out.push_str(u);
                out.push_str(
                    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>

",
                );
                out.push_str(a);
                out.push_str("<|eot_id|>");
            }
            out.push_str(
                "<|start_header_id|>user<|end_header_id|>

",
            );
            out.push_str(user_msg);
            out.push_str(
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>

",
            );
            return out;
        }
        user_msg.to_string()
    }

    fn encode_byte_bpe(&self, text: &str, out: &mut Vec<u32>) {
        const SPECIALS: &[&str] = &[
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<think>",
            "</think>",
        ];
        let active: Vec<(&str, u32)> = SPECIALS
            .iter()
            .filter_map(|&tok| self.token_to_id.get(tok).map(|&id| (tok, id)))
            .collect();

        if active.is_empty() {
            self.encode_byte_bpe_plain(text, out);
            return;
        }

        let mut rest = text;
        while !rest.is_empty() {
            let mut next_match: Option<(usize, &str, u32)> = None;
            for &(tok, id) in &active {
                if let Some(idx) = rest.find(tok) {
                    let better = match next_match {
                        None => true,
                        Some((best_idx, best_tok, _)) => {
                            idx < best_idx || (idx == best_idx && tok.len() > best_tok.len())
                        }
                    };
                    if better {
                        next_match = Some((idx, tok, id));
                    }
                }
            }
            match next_match {
                Some((idx, tok, id)) => {
                    if idx > 0 {
                        self.encode_byte_bpe_plain(&rest[..idx], out);
                    }
                    out.push(id);
                    rest = &rest[idx + tok.len()..];
                }
                None => {
                    self.encode_byte_bpe_plain(rest, out);
                    break;
                }
            }
        }
    }

    fn encode_byte_bpe_plain(&self, text: &str, out: &mut Vec<u32>) {
        let chunks = pretokenize_words(text);
        for chunk in chunks {
            let mut symbols: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            loop {
                if symbols.len() < 2 {
                    break;
                }
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                for i in 0..symbols.len() - 1 {
                    if let Some(&rank) = self
                        .merges
                        .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else { break };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            }

            for sym in symbols {
                if let Some(&id) = self.token_to_id.get(&sym) {
                    out.push(id);
                }
            }
        }
    }

    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = format!("▁{}", text.replace(' ', "▁"));
        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_idx = None;
            for i in 0..symbols.len() - 1 {
                let cand = format!("{}{}", symbols[i], symbols[i + 1]);
                if let Some(&id) = self.token_to_id.get(&cand) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if sc > best_score {
                        best_score = sc;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                for b in sym.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex_tok) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        match self.kind {
            TokenizerKind::ByteBpe => {
                let mut bytes = Vec::with_capacity(piece.len());
                for ch in piece.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                bytes
            }
            TokenizerKind::SentencePiece => {
                if piece.len() == 6
                    && piece.starts_with("<0x")
                    && piece.ends_with('>')
                    && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
                {
                    return vec![b];
                }
                piece.replace('▁', " ").into_bytes()
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(&self.decode_token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// Lightweight GPT-2/Qwen-compatible word splitter preserving leading spaces and newlines.
fn pretokenize_words(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            i += 1;
            chunks.push(&text[start..i]);
            continue;
        }
        if bytes[i] == b' ' {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
        } else if i < bytes.len() && bytes[i].is_ascii_digit() {
            // Qwen / Llama-3 split numbers up to 3 digits at a time
            let mut n = 0;
            while i < bytes.len() && bytes[i].is_ascii_digit() && n < 3 {
                i += 1;
                n += 1;
            }
        } else if i < bytes.len() {
            let ch = text[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_bpe_roundtrip_ascii_and_utf8() {
        let (b2c, _) = build_gpt2_byte_maps();
        let mut vocab: Vec<String> = (0u8..=255u8).map(|b| b2c[b as usize].to_string()).collect();
        vocab.push("he".to_string());
        vocab.push("ll".to_string());
        vocab.push("hell".to_string());
        vocab.push("hello".to_string());
        let tok = Tokenizer::new_byte_bpe(
            vocab,
            &[("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o")],
            0,
        );
        let ids = tok.encode("hello 世界!", false);
        assert_eq!(tok.decode(&ids), "hello 世界!");
        assert_eq!(ids[0], tok.token_id("hello").unwrap());
    }

    #[test]
    fn byte_bpe_preserves_chatml_special_tokens() {
        let (b2c, _) = build_gpt2_byte_maps();
        let mut vocab: Vec<String> = (0u8..=255u8).map(|b| b2c[b as usize].to_string()).collect();
        vocab.push("<|im_start|>".to_string());
        vocab.push("<|im_end|>".to_string());
        let im_start = 256u32;
        let im_end = 257u32;
        let tok = Tokenizer::new_byte_bpe(vocab, &[], im_end);
        let prompt = tok.format_chat_prompt(None, &[], "hi");
        let ids = tok.encode(&prompt, false);
        assert_eq!(ids[0], im_start);
        assert!(ids.contains(&im_end));
        assert_eq!(ids.iter().filter(|&&id| id == im_start).count(), 2);
    }
}
