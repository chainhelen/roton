use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr;
use std::slice;

const PROT_READ: i32 = 0x01;
const MAP_PRIVATE: i32 = 0x02;
const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
    fn sysconf(name: i32) -> i64;
}

#[cfg(target_os = "macos")]
const SC_PAGESIZE: i32 = 29;
#[cfg(target_os = "linux")]
const SC_PAGESIZE: i32 = 30;

/// Returns the OS virtual memory page size in bytes (16384 on Apple Silicon, 4096 on x86_64).
pub fn page_size() -> usize {
    let ps = unsafe { sysconf(SC_PAGESIZE) };
    if ps > 0 { ps as usize } else { 4096 }
}

/// Read-only POSIX memory-mapped file suitable for zero-copy Metal `newBufferWithBytesNoCopy`.
pub struct MmapFile {
    ptr: *mut u8,
    len: usize,
    _file: File,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot mmap empty file",
            ));
        }

        let mapped = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if mapped == MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            ptr: mapped as *mut u8,
            len,
            _file: file,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Page-aligned mapping size for Metal `newBufferWithBytesNoCopy`.
    #[inline]
    pub fn page_aligned_len(&self) -> usize {
        let ps = page_size();
        self.len.div_ceil(ps) * ps
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mmap_roundtrip_temp_file() {
        let path = std::env::temp_dir().join(format!("roton_mmap_test_{}.bin", std::process::id()));
        {
            let mut f = File::create(&path).expect("create temp");
            f.write_all(b"ROTON_ZERO_COPY_MMAP_OK").expect("write temp");
        }
        let mapped = MmapFile::open(&path).expect("mmap open");
        assert_eq!(mapped.as_slice(), b"ROTON_ZERO_COPY_MMAP_OK");
        assert_eq!(mapped.as_ptr() as usize % page_size(), 0);
        drop(mapped);
        let _ = std::fs::remove_file(&path);
    }
}
