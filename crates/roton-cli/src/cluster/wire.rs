//! Private, versioned TCP protocol. All numbers and float32 activations are little endian.
use std::io::{self, Read, Write};

pub const MAGIC: &[u8] = b"ROTON\0\x01";
pub const MAX_FRAME: usize = 4 * 1024 * 1024;
pub const STEP: u8 = 2;
pub const HIDDEN: u8 = 3;
pub const TOKEN: u8 = 4;
pub const ACK: u8 = 5;
pub const ERROR: u8 = 255;

pub fn write_frame(w: &mut impl Write, body: &[u8]) -> io::Result<()> {
    if body.is_empty() || body.len() > MAX_FRAME {
        return Err(io::Error::other("invalid frame length"));
    }
    w.write_all(&(body.len() as u32).to_le_bytes())?;
    w.write_all(body)
}

pub fn read_frame(r: &mut impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut size = [0; 4];
    r.read_exact(&mut size)?;
    let size = u32::from_le_bytes(size) as usize;
    if size == 0 || size > limit.min(MAX_FRAME) {
        return Err(io::Error::other("invalid frame length"));
    }
    let mut body = vec![0; size];
    r.read_exact(&mut body)?;
    Ok(body)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Info {
    pub sha: [u8; 32],
    pub total: usize,
    pub start: usize,
    pub end: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub context: usize,
    pub weights: u64,
    pub kv: u64,
}

impl Info {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![1];
        out.extend(self.sha);
        for n in [
            self.total,
            self.start,
            self.end,
            self.hidden,
            self.vocab,
            self.context,
        ] {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(self.weights.to_le_bytes());
        out.extend(self.kv.to_le_bytes());
        out
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        check_error(bytes)?;
        if bytes.len() != 73 || bytes[0] != 1 {
            return Err("invalid worker hello or protocol version".into());
        }
        let n = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        Ok(Self {
            sha: bytes[1..33].try_into().unwrap(),
            total: n(33),
            start: n(37),
            end: n(41),
            hidden: n(45),
            vocab: n(49),
            context: n(53),
            weights: u64::from_le_bytes(bytes[57..65].try_into().unwrap()),
            kv: u64::from_le_bytes(bytes[65..73].try_into().unwrap()),
        })
    }
}

pub fn check_error(bytes: &[u8]) -> Result<(), String> {
    if bytes.first() == Some(&ERROR) {
        return Err(format!("worker: {}", String::from_utf8_lossy(&bytes[1..])));
    }
    Ok(())
}

pub fn validate_chain(infos: &[Info], expected: &Info) -> Result<(), String> {
    if infos.is_empty() || infos.len() > 64 {
        return Err("expected 1..64 workers".into());
    }
    let mut next = 0;
    for info in infos {
        if info.sha != expected.sha {
            return Err("worker GGUF SHA-256 differs from coordinator".into());
        }
        if info.total != expected.total
            || info.hidden != expected.hidden
            || info.vocab != expected.vocab
        {
            return Err("worker model dimensions differ from coordinator".into());
        }
        if info.start != next || info.end <= info.start || info.end > expected.total {
            return Err(
                "worker ranges must be ordered, contiguous, non-overlapping and cover every layer"
                    .into(),
            );
        }
        if info.context < expected.context {
            return Err("worker context is smaller than prompt + max_tokens".into());
        }
        next = info.end;
    }
    if next != expected.total {
        return Err("worker ranges do not cover the final layer".into());
    }
    Ok(())
}

pub fn floats(bytes: &[u8], dim: usize) -> Result<Vec<f32>, String> {
    if bytes.len() != dim.checked_mul(4).ok_or("hidden size overflow")? {
        return Err("invalid hidden state length".into());
    }
    let out: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    if out.iter().any(|x| !x.is_finite()) {
        return Err("non-finite hidden states".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn info(start: usize, end: usize) -> Info {
        Info {
            sha: [4; 32],
            total: 4,
            start,
            end,
            hidden: 128,
            vocab: 100,
            context: 32,
            weights: 123,
            kv: 456,
        }
    }
    #[test]
    fn bounded_and_truncated_frames() {
        for size in [0u32, u32::MAX, 17] {
            assert!(read_frame(&mut &size.to_le_bytes()[..], 16).is_err());
        }
        assert!(read_frame(&mut &[3, 0, 0, 0, 1][..], 16).is_err());
        let mut out = Vec::new();
        write_frame(&mut out, b"hello").unwrap();
        assert_eq!(read_frame(&mut &out[..], 16).unwrap(), b"hello");
        assert!(floats(&[0, 0, 128, 127], 1).is_err());
        assert!(floats(&[0; 3], 1).is_err());
    }
    #[test]
    fn identity_and_complete_ordered_coverage() {
        let expected = info(0, 4);
        assert_eq!(Info::decode(&expected.encode()).unwrap(), expected);
        assert!(validate_chain(&[info(0, 2), info(2, 4)], &expected).is_ok());
        for chain in [
            vec![],
            vec![info(0, 2)],
            vec![info(2, 4), info(0, 2)],
            vec![info(0, 3), info(2, 4)],
            vec![info(0, 1), info(2, 4)],
            vec![info(0, 5)],
        ] {
            assert!(validate_chain(&chain, &expected).is_err());
        }
        let mut other = expected.clone();
        other.sha[0] ^= 1;
        assert!(validate_chain(&[other], &expected).is_err());
        let mut other = expected.clone();
        other.context = 31;
        assert!(validate_chain(&[other], &expected).is_err());
    }
}
