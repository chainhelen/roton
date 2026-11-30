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
        n_elements.div_ceil(blk_elems).checked_mul(blk_bytes)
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

    for blk in src.as_chunks::<Q8_0_BLOCK_SIZE>().0 {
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

    for blk in src.as_chunks::<Q4_0_BLOCK_SIZE>().0 {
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

/// GGML Q4_K super-block: 256 elements in 144 bytes (d:f16, dmin:f16, scales[12], qs[128]).
pub const Q4_K_BLOCK_SIZE: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// GGML Q5_0: d:f16, high bits[4], low nibbles[16].
pub const Q5_0_BLOCK_SIZE: usize = 32;
pub const Q5_0_BLOCK_BYTES: usize = 22;
/// GGML Q5_1 adds a per-block minimum to the Q5_0 layout.
pub const Q5_1_BLOCK_BYTES: usize = 24;
/// GGML Q5_K: d:f16, dmin:f16, scales[12], high bits[32], low nibbles[128].
pub const Q5_K_BLOCK_SIZE: usize = 256;
pub const Q5_K_BLOCK_BYTES: usize = 176;

pub fn dequantize_q5_0_block(blk: &[u8], dst: &mut [f32]) {
    assert_eq!(blk.len(), Q5_0_BLOCK_BYTES);
    assert_eq!(dst.len(), Q5_0_BLOCK_SIZE);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let high = u32::from_le_bytes(blk[2..6].try_into().unwrap());
    for (i, value) in dst.iter_mut().enumerate() {
        let low = (blk[6 + i % 16] >> (4 * (i / 16))) & 15;
        let q = low as i32 + (((high >> i) & 1) as i32 * 16) - 16;
        *value = d * q as f32;
    }
}

pub fn dequantize_q5_k_block(blk: &[u8], dst: &mut [f32]) {
    assert_eq!(blk.len(), Q5_K_BLOCK_BYTES);
    assert_eq!(dst.len(), Q5_K_BLOCK_SIZE);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    for group in 0..8 {
        let (scale, min) = get_scale_min_k4(group, &blk[4..16]);
        for j in 0..32 {
            let low = (blk[48 + (group / 2) * 32 + j] >> (4 * (group % 2))) & 15;
            let high = (blk[16 + j] >> group) & 1;
            dst[group * 32 + j] = (d * scale as f32) * (low + high * 16) as f32 - dmin * min as f32;
        }
    }
}

pub fn dequantize_q5_1_block(blk: &[u8], dst: &mut [f32]) {
    assert_eq!(blk.len(), Q5_1_BLOCK_BYTES);
    assert_eq!(dst.len(), Q5_0_BLOCK_SIZE);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let high = u32::from_le_bytes(blk[4..8].try_into().unwrap());
    for (i, value) in dst.iter_mut().enumerate() {
        let low = (blk[8 + i % 16] >> (4 * (i / 16))) & 15;
        *value = d * (low as u32 + ((high >> i) & 1) * 16) as f32 + min;
    }
}

/// GGML Q6_K super-block: 256 elements in 210 bytes (ql[128], qh[64], scales[16], d:f16).
pub const Q6_K_BLOCK_SIZE: usize = 256;
pub const Q6_K_BLOCK_BYTES: usize = 210;

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

/// Dequantizes a single GGML Q4_K super-block (144 bytes -> 256 f32 values).
pub fn dequantize_q4_k_block(blk: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(blk.len(), Q4_K_BLOCK_BYTES);
    debug_assert_eq!(dst.len(), Q4_K_BLOCK_SIZE);
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qs = &blk[16..144];

    let mut is = 0usize;
    let mut out_i = 0usize;
    for chunk in 0..4 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * (sc1 as f32);
        let min1 = dmin * (m1 as f32);
        let d2 = d * (sc2 as f32);
        let min2 = dmin * (m2 as f32);

        for &byte in q {
            dst[out_i] = d1 * ((byte & 0x0f) as f32) - min1;
            out_i += 1;
        }
        for &byte in q {
            dst[out_i] = d2 * ((byte >> 4) as f32) - min2;
            out_i += 1;
        }
        is += 2;
    }
}

/// Dequantizes a single GGML Q6_K super-block (210 bytes -> 256 f32 values).
pub fn dequantize_q6_k_block(blk: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(blk.len(), Q6_K_BLOCK_BYTES);
    debug_assert_eq!(dst.len(), Q6_K_BLOCK_SIZE);
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));

    for half in 0..2 {
        let ql_h = &ql[half * 64..(half + 1) * 64];
        let qh_h = &qh[half * 32..(half + 1) * 32];
        let sc_h = &sc[half * 8..(half + 1) * 8];
        let y_off = half * 128;

        for l in 0..32 {
            let is = l / 16;
            let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
            let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
            let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
            let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;

            dst[y_off + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
            dst[y_off + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
            dst[y_off + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
            dst[y_off + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Reference CPU Q4_K GEMV: y[out_dim] = W_q4k[out_dim, in_dim] * x[in_dim].
pub fn q4_k_gemv_cpu(w: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    assert_eq!(in_dim % Q4_K_BLOCK_SIZE, 0);
    let nb = in_dim / Q4_K_BLOCK_SIZE;
    let row_bytes = nb * Q4_K_BLOCK_BYTES;
    assert_eq!(w.len(), out_dim * row_bytes);
    let mut y = vec![0.0f32; out_dim];
    let mut tmp = [0.0f32; Q4_K_BLOCK_SIZE];
    for (row, dst) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let off = row * row_bytes + b * Q4_K_BLOCK_BYTES;
            dequantize_q4_k_block(&w[off..off + Q4_K_BLOCK_BYTES], &mut tmp);
            let xb = &x[b * Q4_K_BLOCK_SIZE..(b + 1) * Q4_K_BLOCK_SIZE];
            for (wv, xv) in tmp.iter().zip(xb) {
                acc += wv * xv;
            }
        }
        *dst = acc;
    }
    y
}

/// Reference CPU Q6_K GEMV: y[out_dim] = W_q6k[out_dim, in_dim] * x[in_dim].
pub fn q6_k_gemv_cpu(w: &[u8], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    assert_eq!(in_dim % Q6_K_BLOCK_SIZE, 0);
    let nb = in_dim / Q6_K_BLOCK_SIZE;
    let row_bytes = nb * Q6_K_BLOCK_BYTES;
    assert_eq!(w.len(), out_dim * row_bytes);
    let mut y = vec![0.0f32; out_dim];
    let mut tmp = [0.0f32; Q6_K_BLOCK_SIZE];
    for (row, dst) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let off = row * row_bytes + b * Q6_K_BLOCK_BYTES;
            dequantize_q6_k_block(&w[off..off + Q6_K_BLOCK_BYTES], &mut tmp);
            let xb = &x[b * Q6_K_BLOCK_SIZE..(b + 1) * Q6_K_BLOCK_SIZE];
            for (wv, xv) in tmp.iter().zip(xb) {
                acc += wv * xv;
            }
        }
        *dst = acc;
    }
    y
}

/// Dequantizes one row of a tensor (used for embedding lookup & 1D norms).
pub fn dequantize_row_to_f32(
    dtype: GgmlType,
    row_bytes: &[u8],
    dst: &mut [f32],
) -> Result<(), String> {
    let n = dst.len();
    let (block, _) = dtype
        .block_layout()
        .ok_or_else(|| format!("unknown dtype: {dtype}"))?;
    if !(n as u64).is_multiple_of(block)
        || dtype.tensor_bytes(n as u64) != Some(row_bytes.len() as u64)
    {
        return Err(format!(
            "invalid {dtype} row: {n} elements, {} bytes",
            row_bytes.len()
        ));
    }
    match dtype {
        GgmlType::F32 => {
            for (i, chunk) in row_bytes.as_chunks::<4>().0.iter().take(n).enumerate() {
                dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(())
        }
        GgmlType::F16 => {
            for (i, chunk) in row_bytes.as_chunks::<2>().0.iter().take(n).enumerate() {
                dst[i] = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            Ok(())
        }
        GgmlType::Q8_0 => {
            for b in 0..(n / 32) {
                let off = b * 34;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                for i in 0..32 {
                    dst[b * 32 + i] = d * (row_bytes[off + 2 + i] as i8 as f32);
                }
            }
            Ok(())
        }
        GgmlType::Q4_0 => {
            for b in 0..(n / 32) {
                let off = b * 18;
                let d = f16_to_f32(u16::from_le_bytes([row_bytes[off], row_bytes[off + 1]]));
                for j in 0..16 {
                    let bv = row_bytes[off + 2 + j];
                    dst[b * 32 + j] = d * (((bv & 0x0f) as i32 - 8) as f32);
                    dst[b * 32 + j + 16] = d * ((((bv >> 4) & 0x0f) as i32 - 8) as f32);
                }
            }
            Ok(())
        }
        GgmlType::Q5_0 => {
            for (src, dst) in row_bytes
                .as_chunks::<Q5_0_BLOCK_BYTES>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<Q5_0_BLOCK_SIZE>().0.iter_mut())
            {
                dequantize_q5_0_block(src, dst);
            }
            Ok(())
        }
        GgmlType::Q5_1 => {
            for (src, dst) in row_bytes
                .as_chunks::<Q5_1_BLOCK_BYTES>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<Q5_0_BLOCK_SIZE>().0.iter_mut())
            {
                dequantize_q5_1_block(src, dst);
            }
            Ok(())
        }
        GgmlType::Q5K => {
            for (src, dst) in row_bytes
                .as_chunks::<Q5_K_BLOCK_BYTES>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<Q5_K_BLOCK_SIZE>().0.iter_mut())
            {
                dequantize_q5_k_block(src, dst);
            }
            Ok(())
        }
        GgmlType::Q4K => {
            for b in 0..(n / 256) {
                let off = b * 144;
                dequantize_q4_k_block(&row_bytes[off..off + 144], &mut dst[b * 256..(b + 1) * 256]);
            }
            Ok(())
        }
        GgmlType::Q6K => {
            for b in 0..(n / 256) {
                let off = b * 210;
                dequantize_q6_k_block(&row_bytes[off..off + 210], &mut dst[b * 256..(b + 1) * 256]);
            }
            Ok(())
        }
        other => Err(format!("unsupported row dequantization dtype: {other}")),
    }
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
