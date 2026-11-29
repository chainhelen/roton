use std::fmt;

/// GGML tensor data types supported by GGUF v2/v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Iq1M = 29,
    Bf16 = 30,
    Unknown(u32),
}

impl GgmlType {
    pub fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::I8 => 24,
            Self::I16 => 25,
            Self::I32 => 26,
            Self::I64 => 27,
            Self::F64 => 28,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Unknown(v) => v,
        }
    }

    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            other => Self::Unknown(other),
        }
    }

    /// Returns `(block_elements, block_bytes)` if known.
    pub fn block_layout(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 | Self::I32 => Some((1, 4)),
            Self::F16 | Self::Bf16 | Self::I16 => Some((1, 2)),
            Self::I8 => Some((1, 1)),
            Self::I64 | Self::F64 => Some((1, 8)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Iq2Xxs => Some((256, 66)),
            Self::Iq2Xs => Some((256, 74)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Iq1S => Some((256, 50)),
            Self::Iq4Nl => Some((32, 18)),
            Self::Iq3S => Some((256, 110)),
            Self::Iq2S => Some((256, 82)),
            Self::Iq4Xs => Some((256, 136)),
            Self::Iq1M => Some((256, 56)),
            Self::Unknown(_) => None,
        }
    }

    /// Computes exact tensor byte length given total element count.
    pub fn tensor_bytes(self, n_elements: u64) -> Option<u64> {
        let (blk_elems, blk_bytes) = self.block_layout()?;
        Some(n_elements.div_ceil(blk_elems) * blk_bytes)
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "F32"),
            Self::F16 => write!(f, "F16"),
            Self::Bf16 => write!(f, "BF16"),
            Self::Q4_0 => write!(f, "Q4_0"),
            Self::Q4_1 => write!(f, "Q4_1"),
            Self::Q5_0 => write!(f, "Q5_0"),
            Self::Q5_1 => write!(f, "Q5_1"),
            Self::Q8_0 => write!(f, "Q8_0"),
            Self::Q8_1 => write!(f, "Q8_1"),
            Self::Q2K => write!(f, "Q2_K"),
            Self::Q3K => write!(f, "Q3_K"),
            Self::Q4K => write!(f, "Q4_K"),
            Self::Q5K => write!(f, "Q5_K"),
            Self::Q6K => write!(f, "Q6_K"),
            Self::Q8K => write!(f, "Q8_K"),
            Self::Iq2Xxs => write!(f, "IQ2_XXS"),
            Self::Iq2Xs => write!(f, "IQ2_XS"),
            Self::Iq3Xxs => write!(f, "IQ3_XXS"),
            Self::Iq1S => write!(f, "IQ1_S"),
            Self::Iq4Nl => write!(f, "IQ4_NL"),
            Self::Iq3S => write!(f, "IQ3_S"),
            Self::Iq2S => write!(f, "IQ2_S"),
            Self::Iq4Xs => write!(f, "IQ4_XS"),
            Self::Iq1M => write!(f, "IQ1_M"),
            Self::I8 => write!(f, "I8"),
            Self::I16 => write!(f, "I16"),
            Self::I32 => write!(f, "I32"),
            Self::I64 => write!(f, "I64"),
            Self::F64 => write!(f, "F64"),
            Self::Unknown(id) => write!(f, "UNKNOWN({id})"),
        }
    }
}

/// Convert IEEE-754 f32 to IEEE-754 binary16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        return if frac != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased + 13) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rounded = (mant + half_lsb) >> shift;
        return sign | (rounded as u16);
    }

    let new_exp = ((unbiased + 15) as u16) << 10;
    let rounded_frac = frac + 0x0000_0fff + ((frac >> 13) & 1);
    if (rounded_frac & 0x0080_0000) != 0 {
        return sign | (new_exp + 0x0400);
    }
    sign | new_exp | ((rounded_frac >> 13) as u16)
}

/// Convert IEEE-754 binary16 to f32.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (frac << 13));
    }
    let e = exp + (127 - 15);
    f32::from_bits(sign | (e << 23) | (frac << 13))
}

/// GGML Q8_0 block: 2-byte f16 scale followed by 32 int8 quants (34 bytes per 32 elements).
pub const Q8_0_BLOCK_SIZE: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// GGML Q4_0 block: 2-byte f16 scale followed by 16 packed bytes (32 unsigned 4-bit nibbles, offset -8) (18 bytes per 32 elements).
pub const Q4_0_BLOCK_SIZE: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Quantizes `src` (length multiple of 32) into GGML Q8_0 byte blocks.
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % Q8_0_BLOCK_SIZE, 0);
    let n_blocks = src.len() / Q8_0_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q8_0_BLOCK_BYTES);

    for blk in src.chunks_exact(Q8_0_BLOCK_SIZE) {
        let amax = blk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in blk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Quantizes `src` (length multiple of 32) into GGML Q4_0 byte blocks (split-half nibble order matching ggml).
pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % Q4_0_BLOCK_SIZE, 0);
    let n_blocks = src.len() / Q4_0_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_blocks * Q4_0_BLOCK_BYTES);

    for blk in src.chunks_exact(Q4_0_BLOCK_SIZE) {
        let mut amax = 0.0f32;
        let mut max_signed = 0.0f32;
        for &v in blk {
            if v.abs() > amax {
                amax = v.abs();
                max_signed = v;
            }
        }
        let d = max_signed / -8.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        // GGML Q4_0 layout: byte j packs low nibble = elem[j], high nibble = elem[j + 16]
        for j in 0..16 {
            let x0 = blk[j] * id;
            let x1 = blk[j + 16] * id;
            let q0 = ((x0 + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((x1 + 8.5).floor() as i32).clamp(0, 15) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

/// Reference CPU Q8_0 matrix-vector product: y[out_dim] = W[out_dim, in_dim] * x[in_dim].
pub fn q8_0_gemv_cpu(w_q8: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    assert_eq!(in_dim % Q8_0_BLOCK_SIZE, 0);
    let blocks_per_row = in_dim / Q8_0_BLOCK_SIZE;
    let row_bytes = blocks_per_row * Q8_0_BLOCK_BYTES;
    assert_eq!(w_q8.len(), out_dim * row_bytes);
    assert_eq!(x.len(), in_dim);

    let mut y = vec![0.0f32; out_dim];
    for (row, dst) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        let rbase = row * row_bytes;
        for b in 0..blocks_per_row {
            let off = rbase + b * Q8_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([w_q8[off], w_q8[off + 1]]));
            let mut sum = 0.0f32;
            let xbase = b * Q8_0_BLOCK_SIZE;
            for i in 0..Q8_0_BLOCK_SIZE {
                let q = w_q8[off + 2 + i] as i8 as f32;
                sum += q * x[xbase + i];
            }
            acc += d * sum;
        }
        *dst = acc;
    }
    y
}

/// Reference CPU Q4_0 matrix-vector product: y[out_dim] = W[out_dim, in_dim] * x[in_dim].
pub fn q4_0_gemv_cpu(w_q4: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    assert_eq!(in_dim % Q4_0_BLOCK_SIZE, 0);
    let blocks_per_row = in_dim / Q4_0_BLOCK_SIZE;
    let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
    assert_eq!(w_q4.len(), out_dim * row_bytes);
    assert_eq!(x.len(), in_dim);

    let mut y = vec![0.0f32; out_dim];
    for (row, dst) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        let rbase = row * row_bytes;
        for b in 0..blocks_per_row {
            let off = rbase + b * Q4_0_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([w_q4[off], w_q4[off + 1]]));
            let mut sum = 0.0f32;
            let xbase = b * Q4_0_BLOCK_SIZE;
            for j in 0..16 {
                let byte = w_q4[off + 2 + j];
                let q0 = ((byte & 0x0f) as i32 - 8) as f32;
                let q1 = (((byte >> 4) & 0x0f) as i32 - 8) as f32;
                sum += q0 * x[xbase + j] + q1 * x[xbase + j + 16];
            }
            acc += d * sum;
        }
        *dst = acc;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_normal_and_special() {
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 0.125, 65504.0, 0.000061035156] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= 1e-3, "v={v} back={back}");
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn q4k_tensor_byte_size() {
        assert_eq!(GgmlType::Q4K.tensor_bytes(4096), Some(16 * 144));
        assert_eq!(GgmlType::F16.tensor_bytes(4096), Some(8192));
    }
}
