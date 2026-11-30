#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    /// <= 0.0 selects deterministic greedy argmax.
    pub temperature: f32,
    /// Nucleus sampling cumulative probability threshold in (0, 1].
    pub top_p: f32,
    /// Deterministic PRNG seed for reproducible non-greedy sampling.
    pub seed: u64,
}

impl SamplerConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 42,
        }
    }
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self::greedy()
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            cfg.seed
        };
        Self {
            cfg,
            rng_state: seed,
        }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let bits = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40; // 24-bit mantissa
        (bits as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.cfg.temperature <= 0.0 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            return best_id;
        }

        let inv_temp = 1.0 / self.cfg.temperature;
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        let mut probs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, ((v - max_logit) * inv_temp).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        if !sum.is_finite() || sum <= 0.0 {
            return 0;
        }
        let inv_sum = 1.0 / sum;
        for (_, p) in &mut probs {
            *p *= inv_sum;
        }

        let top_p = self.cfg.top_p.clamp(1e-6, 1.0);
        if top_p < 1.0 {
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut cum = 0.0f32;
            let mut keep = probs.len();
            for (idx, &(_, p)) in probs.iter().enumerate() {
                cum += p;
                if cum >= top_p {
                    keep = idx + 1;
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let kept_sum: f32 = probs.iter().map(|&(_, p)| p).sum();
            let target = self.next_f32() * kept_sum;
            let mut acc = 0.0f32;
            for &(id, p) in &probs {
                acc += p;
                if acc >= target {
                    return id;
                }
            }
            return probs[0].0;
        }

        let target = self.next_f32();
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if acc >= target {
                return id;
            }
        }
        probs.last().map(|&(id, _)| id).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_top_p_sampling() {
        let logits = [0.1f32, 3.5, 2.0, -4.0];
        let mut greedy = Sampler::new(SamplerConfig::greedy());
        assert_eq!(greedy.sample(&logits), 1);

        let cfg = SamplerConfig {
            temperature: 0.7,
            top_p: 0.8,
            seed: 12345,
        };
        let mut s1 = Sampler::new(cfg);
        let mut s2 = Sampler::new(cfg);
        let seq1: Vec<u32> = (0..10).map(|_| s1.sample(&logits)).collect();
        let seq2: Vec<u32> = (0..10).map(|_| s2.sample(&logits)).collect();
        assert_eq!(seq1, seq2);
        assert!(seq1.iter().all(|&id| id == 1 || id == 2));
    }
}
