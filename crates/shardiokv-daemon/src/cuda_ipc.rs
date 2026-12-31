//! Zero-copy discrete-GPU `CUDA IPC` pool (`cudaIpcOpenMemHandle` / `cudaMemcpy` /
//! `cudaIpcCloseMemHandle`) loaded dynamically via `dlopen(libcudart.so)` with zero
//! compile-time CUDA SDK dependency.

use std::ffi::{CStr, CString, c_int, c_uint, c_void};
use std::io;
use std::ptr;

use shardiokv_ipc::ShmError;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 1;

/// Standard 64-byte `cudaIpcMemHandle_t` ABI struct.
#[repr(C)]
#[derive(Clone, Copy)]
struct CudaIpcMemHandle {
    reserved: [u8; 64],
}

type CudaIpcOpenFn = unsafe extern "C" fn(*mut *mut c_void, CudaIpcMemHandle, c_uint) -> c_int;
type CudaIpcCloseFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaSyncFn = unsafe extern "C" fn() -> c_int;

unsafe fn open_cudart() -> Option<*mut c_void> {
    for path in [
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
    ] {
        if let Ok(c) = CString::new(path) {
            let lib = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !lib.is_null() {
                return Some(lib);
            }
        }
    }
    None
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &CStr) -> Option<T> {
    let sym = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if sym.is_null() {
        return None;
    }
    Some(unsafe { std::mem::transmute_copy(&sym) })
}

/// Zero-copy GPU VRAM slab opened from an inference engine via `cudaIpcOpenMemHandle`.
///
/// Releasing via `UnregisterPool` (or connection drop) invokes `cudaIpcCloseMemHandle`
/// cleanly so engine deep-park (`torch-memory-saver`) never holds dangling GPU mappings.
pub struct CudaIpcPool {
    _cudart: *mut c_void,
    base_ptr: *mut c_void,
    offset: usize,
    len: usize,
    cuda_ipc_close: CudaIpcCloseFn,
    cuda_memcpy: CudaMemcpyFn,
    cuda_sync: CudaSyncFn,
}

// SAFETY: Access is serialized by the daemon's pool mutex and explicit RPC barriers.
unsafe impl Send for CudaIpcPool {}
unsafe impl Sync for CudaIpcPool {}

impl CudaIpcPool {
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Opens a remote process's GPU allocation from a 64-byte `cudaIpcMemHandle_t`
    /// (or 72 bytes = `[64B handle || 8B LE byte_offset]` for sub-allocations such as
    /// PyTorch caching allocator slices).
    pub fn from_handle(ipc_handle: &[u8], byte_len: usize) -> Result<Self, ShmError> {
        if byte_len == 0 {
            return Err(ShmError::ZeroLength);
        }
        let (raw_handle, offset) = match ipc_handle.len() {
            64 => {
                let mut h = [0u8; 64];
                h.copy_from_slice(ipc_handle);
                (h, 0usize)
            }
            72 => {
                let mut h = [0u8; 64];
                h.copy_from_slice(&ipc_handle[..64]);
                let off = u64::from_le_bytes(ipc_handle[64..72].try_into().unwrap()) as usize;
                (h, off)
            }
            other => {
                return Err(ShmError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "invalid cudaIpcMemHandle length {other} (expected 64 or 72 with u64 offset)"
                    ),
                )));
            }
        };

        unsafe {
            let cudart = open_cudart().ok_or_else(|| {
                ShmError::Io(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "libcudart.so not found; CudaIpc requires NVIDIA CUDA runtime",
                ))
            })?;
            let cuda_ipc_open: CudaIpcOpenFn = load_sym(cudart, c"cudaIpcOpenMemHandle")
                .ok_or_else(|| ShmError::Io(io::Error::other("missing cudaIpcOpenMemHandle")))?;
            let cuda_ipc_close: CudaIpcCloseFn = load_sym(cudart, c"cudaIpcCloseMemHandle")
                .ok_or_else(|| ShmError::Io(io::Error::other("missing cudaIpcCloseMemHandle")))?;
            let cuda_memcpy: CudaMemcpyFn = load_sym(cudart, c"cudaMemcpy")
                .ok_or_else(|| ShmError::Io(io::Error::other("missing cudaMemcpy")))?;
            let cuda_sync: CudaSyncFn = load_sym(cudart, c"cudaDeviceSynchronize")
                .ok_or_else(|| ShmError::Io(io::Error::other("missing cudaDeviceSynchronize")))?;

            let mut base_ptr: *mut c_void = ptr::null_mut();
            let rc = cuda_ipc_open(
                &raw mut base_ptr,
                CudaIpcMemHandle {
                    reserved: raw_handle,
                },
                CUDA_IPC_MEM_LAZY_ENABLE_PEER_ACCESS,
            );
            if rc != 0 || base_ptr.is_null() {
                return Err(ShmError::Io(io::Error::other(format!(
                    "cudaIpcOpenMemHandle failed with CUDA error {rc}"
                ))));
            }

            Ok(Self {
                _cudart: cudart,
                base_ptr,
                offset,
                len: byte_len,
                cuda_ipc_close,
                cuda_memcpy,
                cuda_sync,
            })
        }
    }

    /// Reads concatenated GPU slots directly from remote VRAM into host bytes (`cudaMemcpy D2H`).
    pub fn gather_slots(&self, slot_ids: &[u32], slot_bytes: usize) -> Result<Vec<u8>, ShmError> {
        let total = slot_ids
            .len()
            .checked_mul(slot_bytes)
            .ok_or(ShmError::SlotOutOfBounds {
                slot_id: 0,
                slot_bytes,
                pool_len: self.len,
            })?;
        // Validate every slot before allocating or copying so an out-of-bounds
        // slot never leaves partially gathered KV bytes in a dropped buffer.
        for &slot_id in slot_ids {
            let start =
                (slot_id as usize)
                    .checked_mul(slot_bytes)
                    .ok_or(ShmError::SlotOutOfBounds {
                        slot_id,
                        slot_bytes,
                        pool_len: self.len,
                    })?;
            let end = start
                .checked_add(slot_bytes)
                .ok_or(ShmError::SlotOutOfBounds {
                    slot_id,
                    slot_bytes,
                    pool_len: self.len,
                })?;
            if end > self.len {
                return Err(ShmError::SlotOutOfBounds {
                    slot_id,
                    slot_bytes,
                    pool_len: self.len,
                });
            }
        }
        let mut out = vec![0u8; total];
        for (i, &slot_id) in slot_ids.iter().enumerate() {
            let start = (slot_id as usize) * slot_bytes;
            let dev_src = unsafe { self.base_ptr.cast::<u8>().add(self.offset + start) };
            let rc = unsafe {
                (self.cuda_memcpy)(
                    out[i * slot_bytes..(i + 1) * slot_bytes]
                        .as_mut_ptr()
                        .cast(),
                    dev_src.cast(),
                    slot_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            };
            if rc != 0 {
                crate::arena::zeroize_slice(&mut out);
                return Err(ShmError::Io(io::Error::other(format!(
                    "cudaMemcpy D2H failed with CUDA error {rc}"
                ))));
            }
        }
        Ok(out)
    }

    /// Writes decoded bytes directly back into remote GPU VRAM slots (`cudaMemcpy H2D` + sync).
    pub fn scatter_slots(
        &mut self,
        slot_ids: &[u32],
        slot_bytes: usize,
        src: &[u8],
    ) -> Result<(), ShmError> {
        let expected = slot_ids.len().saturating_mul(slot_bytes);
        if src.len() != expected {
            return Err(ShmError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("scatter len {} != expected {expected}", src.len()),
            )));
        }
        for (i, &slot_id) in slot_ids.iter().enumerate() {
            let start =
                (slot_id as usize)
                    .checked_mul(slot_bytes)
                    .ok_or(ShmError::SlotOutOfBounds {
                        slot_id,
                        slot_bytes,
                        pool_len: self.len,
                    })?;
            let end = start
                .checked_add(slot_bytes)
                .ok_or(ShmError::SlotOutOfBounds {
                    slot_id,
                    slot_bytes,
                    pool_len: self.len,
                })?;
            if end > self.len {
                return Err(ShmError::SlotOutOfBounds {
                    slot_id,
                    slot_bytes,
                    pool_len: self.len,
                });
            }
            let dev_dst = unsafe { self.base_ptr.cast::<u8>().add(self.offset + start) };
            let rc = unsafe {
                (self.cuda_memcpy)(
                    dev_dst.cast(),
                    src[i * slot_bytes..(i + 1) * slot_bytes].as_ptr().cast(),
                    slot_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            };
            if rc != 0 {
                return Err(ShmError::Io(io::Error::other(format!(
                    "cudaMemcpy H2D failed with CUDA error {rc}"
                ))));
            }
        }
        let rc = unsafe { (self.cuda_sync)() };
        if rc != 0 {
            return Err(ShmError::Io(io::Error::other(format!(
                "cudaDeviceSynchronize failed with CUDA error {rc}"
            ))));
        }
        Ok(())
    }
}

impl Drop for CudaIpcPool {
    fn drop(&mut self) {
        if !self.base_ptr.is_null() {
            unsafe {
                let _ = (self.cuda_ipc_close)(self.base_ptr);
            }
            self.base_ptr = ptr::null_mut();
        }
    }
}
