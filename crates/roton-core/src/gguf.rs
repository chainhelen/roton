use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use crate::quant::GgmlType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u32),
    InvalidUtf8,
    UnknownValueType(u32),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidMagic(m) => write!(f, "invalid GGUF magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 string in GGUF metadata"),
            Self::UnknownValueType(t) => write!(f, "unknown GGUF metadata value type: {t}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StringArray(Vec<String>),
    F32Array(Vec<f32>),
    I32Array(Vec<i32>),
    ArraySummary { elem_type: u32, len: u64 },
}

impl MetadataValue {
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str_slice(&self) -> Option<&[String]> {
        match self {
            Self::StringArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_slice(&self) -> Option<&[f32]> {
        match self {
            Self::F32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_slice(&self) -> Option<&[i32]> {
        match self {
            Self::I32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn num_elements(&self) -> u64 {
        self.dims.iter().copied().product::<u64>()
    }

    pub fn byte_len(&self) -> Option<u64> {
        self.dtype
            .tensor_bytes(self.dims.iter().try_fold(1u64, |n, &d| n.checked_mul(d))?)
    }
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: BTreeMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let mut reader = CountingReader::new(BufReader::new(file));
        Self::parse(&mut reader)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, GgufError> {
        let mut reader = CountingReader::new(bytes);
        Self::parse(&mut reader)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata.get("general.architecture")?.as_str()
    }

    pub fn model_name(&self) -> Option<&str> {
        self.metadata.get("general.name")?.as_str()
    }

    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.iter().filter_map(|t| t.byte_len()).sum()
    }

    fn parse<R: Read>(r: &mut CountingReader<R>) -> Result<Self, GgufError> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = read_u32(r)?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = read_u64(r)?;
        let kv_count = read_u64(r)?;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = read_string(r)?;
            let vtype = read_u32(r)?;
            let val = read_value(r, vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .filter(|&a| a > 0)
            .unwrap_or(DEFAULT_ALIGNMENT);

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_string(r)?;
            let n_dims = read_u32(r)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(r)?);
            }
            let dtype = GgmlType::from_u32(read_u32(r)?);
            let offset = read_u64(r)?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        let pos = r.bytes_read();
        let data_offset = pos.div_ceil(alignment) * alignment;

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }
}

struct CountingReader<R> {
    inner: R,
    count: u64,
}

impl<R> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, count: 0 }
    }

    fn bytes_read(&self) -> u64 {
        self.count
    }
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.count += n as u64;
        Ok(n)
    }
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, GgufError> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, GgufError> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, GgufError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, GgufError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

fn skip_exact<R: Read>(r: &mut R, mut n: u64) -> Result<(), GgufError> {
    let mut scratch = [0u8; 4096];
    while n > 0 {
        let chunk = (n as usize).min(scratch.len());
        r.read_exact(&mut scratch[..chunk])?;
        n -= chunk as u64;
    }
    Ok(())
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn read_value<R: Read>(r: &mut R, vtype: u32) -> Result<MetadataValue, GgufError> {
    match vtype {
        0 => Ok(MetadataValue::U8(read_u8(r)?)),
        1 => Ok(MetadataValue::I8(read_u8(r)? as i8)),
        2 => Ok(MetadataValue::U16(read_u16(r)?)),
        3 => Ok(MetadataValue::I16(read_u16(r)? as i16)),
        4 => Ok(MetadataValue::U32(read_u32(r)?)),
        5 => Ok(MetadataValue::I32(read_u32(r)? as i32)),
        6 => Ok(MetadataValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(MetadataValue::Bool(read_u8(r)? != 0)),
        8 => Ok(MetadataValue::String(read_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            const MAX_KEEP_ARRAY: u64 = 512_000;
            if elem_type == 8 && len <= MAX_KEEP_ARRAY {
                let mut out = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    out.push(read_string(r)?);
                }
                return Ok(MetadataValue::StringArray(out));
            }
            if elem_type == 6 && len <= MAX_KEEP_ARRAY {
                let mut out = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    out.push(f32::from_bits(read_u32(r)?));
                }
                return Ok(MetadataValue::F32Array(out));
            }
            if elem_type == 5 && len <= MAX_KEEP_ARRAY {
                let mut out = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    out.push(read_u32(r)? as i32);
                }
                return Ok(MetadataValue::I32Array(out));
            }
            if let Some(sz) = scalar_size(elem_type) {
                skip_exact(r, sz * len)?;
            } else if elem_type == 8 {
                for _ in 0..len {
                    let s_len = read_u64(r)?;
                    skip_exact(r, s_len)?;
                }
            } else {
                for _ in 0..len {
                    let _ = read_value(r, elem_type)?;
                }
            }
            Ok(MetadataValue::ArraySummary { elem_type, len })
        }
        10 => Ok(MetadataValue::U64(read_u64(r)?)),
        11 => Ok(MetadataValue::I64(read_u64(r)? as i64)),
        12 => Ok(MetadataValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(GgufError::UnknownValueType(other)),
    }
}

use crate::mmap::MmapFile;

/// Parsed standard Transformer hyperparameters extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub architecture: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub expert_count: Option<usize>,
    pub experts_used: Option<usize>,
}

impl MetadataValue {
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }
}

impl GgufFile {
    pub fn transformer_config(&self) -> Option<TransformerConfig> {
        let arch = self.architecture()?.to_string();
        let get_u = |suffix: &str| {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let get_f = |suffix: &str| {
            self.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_f32())
        };
        let hidden_size = get_u("embedding_length")?;
        let num_layers = get_u("block_count")?;
        let num_heads = get_u("attention.head_count")?;
        let num_kv_heads = get_u("attention.head_count_kv").unwrap_or(num_heads);
        let head_dim = get_u("attention.key_length")
            .unwrap_or_else(|| hidden_size.checked_div(num_heads).unwrap_or(0));
        let intermediate_size = get_u("feed_forward_length").unwrap_or(hidden_size * 4);
        let rms_norm_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = get_f("rope.freq_base").unwrap_or(10000.0);
        let expert_count = get_u("expert_count");
        let experts_used = get_u("expert_used_count");

        Some(TransformerConfig {
            architecture: arch,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            expert_count,
            experts_used,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
}

/// Zero-copy memory-mapped GGUF checkpoint.
pub struct MappedGguf {
    pub file: GgufFile,
    pub mmap: MmapFile,
}

impl MappedGguf {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let mmap = MmapFile::open(path)?;
        let file = GgufFile::from_bytes(mmap.as_slice())?;
        Ok(Self { file, mmap })
    }

    /// Returns a zero-copy byte slice for a named tensor directly inside the mmap region.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let t = self.file.tensor(name)?;
        let start = self.file.data_offset.checked_add(t.offset)? as usize;
        let len = t.byte_len()? as usize;
        self.mmap.as_slice().get(start..start.checked_add(len)?)
    }

    /// Returns the byte offset of a named tensor relative to the start of the mmap buffer.
    pub fn tensor_file_offset(&self, name: &str) -> Option<usize> {
        let t = self.file.tensor(name)?;
        self.tensor_bytes(name)?;
        usize::try_from(self.file.data_offset.checked_add(t.offset)?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn overflowing_tensor_size_is_rejected() {
        let mut tensor = TensorInfo {
            name: "invalid".into(),
            dims: vec![u64::MAX, 2],
            dtype: GgmlType::F32,
            offset: 0,
        };
        assert_eq!(tensor.byte_len(), None);
        tensor.dims = vec![u64::MAX];
        assert_eq!(tensor.byte_len(), None);
    }

    #[test]
    fn parse_synthetic_gguf_v3() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 kv pairs

        // KV 1: general.architecture = "glm4"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(&mut buf, "glm4");

        // KV 2: glm4.expert_count = 128
        push_str(&mut buf, "glm4.expert_count");
        buf.extend_from_slice(&4u32.to_le_bytes()); // U32
        buf.extend_from_slice(&128u32.to_le_bytes());

        // Tensor 0: blk.0.ffn_gate_exps.weight [4096, 1536, 128], Q4_K, offset 0
        push_str(&mut buf, "blk.0.ffn_gate_exps.weight");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&4096u64.to_le_bytes());
        buf.extend_from_slice(&1536u64.to_le_bytes());
        buf.extend_from_slice(&128u64.to_le_bytes());
        buf.extend_from_slice(&GgmlType::Q4K.to_u32().to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let parsed = GgufFile::from_bytes(&buf).expect("valid GGUF v3");
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.architecture(), Some("glm4"));
        assert_eq!(
            parsed
                .metadata
                .get("glm4.expert_count")
                .and_then(|v| v.as_u64()),
            Some(128)
        );
        assert_eq!(parsed.tensors.len(), 1);
        assert_eq!(parsed.tensors[0].dtype, GgmlType::Q4K);
        assert_eq!(parsed.tensors[0].num_elements(), 4096 * 1536 * 128);
        assert_eq!(parsed.data_offset % 32, 0);
    }
}
