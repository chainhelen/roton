/// Target model families prioritized by roton.
#[derive(Debug, Clone, Copy)]
pub struct ModelProfile {
    pub id: &'static str,
    pub family: &'static str,
    pub params_desc: &'static str,
    pub quant: &'static str,
    pub weight_gb: f64,
    pub dense_resident_gb: f64,
    pub min_ram_gb: f64,
    pub full_ram_gb: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    /// Entire model fits in Metal unified memory (maximum tok/s).
    AllInMemory,
    /// Dense weights stay resident; routed experts stream from NVMe / cluster.
    HybridStreaming,
    /// Insufficient unified memory for dense weights + KV state.
    InsufficientMemory,
}

pub const CATALOG: &[ModelProfile] = &[
    ModelProfile {
        id: "lfm25-24b-q4",
        family: "LFM2.5 MoE",
        params_desc: "24B-A2B",
        quant: "UD-Q4_K_XL",
        weight_gb: 14.5,
        dense_resident_gb: 3.5,
        min_ram_gb: 16.0,
        full_ram_gb: 20.0,
    },
    ModelProfile {
        id: "qwen36-35b-q4",
        family: "Qwen3.6 MoE",
        params_desc: "35B-A3B",
        quant: "Q4_K_M",
        weight_gb: 22.0,
        dense_resident_gb: 5.0,
        min_ram_gb: 16.0,
        full_ram_gb: 28.0,
    },
    ModelProfile {
        id: "glm53-flash-iq2",
        family: "GLM-5.3-Flash MoE",
        params_desc: "321B (KDA+DSA)",
        quant: "UD-IQ2_XXS",
        weight_gb: 95.0,
        dense_resident_gb: 12.0,
        min_ram_gb: 32.0,
        full_ram_gb: 112.0,
    },
    ModelProfile {
        id: "glm53-flash-i4",
        family: "GLM-5.3-Flash MoE",
        params_desc: "321B (KDA+DSA)",
        quant: "INT4-G64",
        weight_gb: 195.0,
        dense_resident_gb: 14.0,
        min_ram_gb: 32.0,
        full_ram_gb: 224.0,
    },
    ModelProfile {
        id: "glm52-744b-i4",
        family: "GLM-5.2 MoE",
        params_desc: "744B-A40B",
        quant: "INT4-G64",
        weight_gb: 429.0,
        dense_resident_gb: 12.0,
        min_ram_gb: 24.0,
        full_ram_gb: 480.0,
    },
];

pub fn evaluate_fit(profile: &ModelProfile, unified_ram_gb: f64) -> FitStatus {
    // macOS Metal residency safely allows ~75-80% of unified memory.
    let usable_gpu_gb = unified_ram_gb * 0.78;
    if usable_gpu_gb >= profile.weight_gb + 4.0 {
        FitStatus::AllInMemory
    } else if unified_ram_gb >= profile.min_ram_gb {
        FitStatus::HybridStreaming
    } else {
        FitStatus::InsufficientMemory
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_48gb_mac() {
        let qwen = &CATALOG[1];
        let glm53 = &CATALOG[2];
        assert_eq!(evaluate_fit(qwen, 48.0), FitStatus::AllInMemory);
        assert_eq!(evaluate_fit(glm53, 48.0), FitStatus::HybridStreaming);
    }
}
