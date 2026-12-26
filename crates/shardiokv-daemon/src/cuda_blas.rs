//! Runtime `dlopen` cuBLAS GPU GEMM accelerator (zero compile-time CUDA SDK dependency).
//!
//! Dynamically loads `libcudart.so` and `libcublas.so` at runtime when an NVIDIA GPU is present,
//! keeping layer PCA bases resident on GPU (~43 MiB) and executing FP32/TF32 Tensor Core GEMMs
//! for KVTC encode (`A @ B`) and decode (`A @ B^T`). Falls back cleanly to `None` on CPU hosts.

use std::ffi::{CStr, CString, c_int, c_void};
use std::ptr;

const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;

type CudaMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type CudaFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaSyncFn = unsafe extern "C" fn() -> c_int;
type CublasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CublasSgemmFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut f32,
    c_int,
) -> c_int;

/// Dynamically loaded CUDA runtime + cuBLAS handle.
pub struct CudaBlas {
    _cudart_lib: *mut c_void,
    _cublas_lib: *mut c_void,
    handle: *mut c_void,
    cuda_malloc: CudaMallocFn,
    cuda_free: CudaFreeFn,
    cuda_memcpy: CudaMemcpyFn,
    cuda_sync: CudaSyncFn,
    cublas_destroy: CublasDestroyFn,
    cublas_sgemm: CublasSgemmFn,
}

// SAFETY: Access to `CudaBlas` is serialized under the daemon/codec mutex.
unsafe impl Send for CudaBlas {}
unsafe impl Sync for CudaBlas {}

/// Owned GPU device buffer of `f32` elements.
pub struct GpuBuf {
    ptr: *mut c_void,
    len: usize,
    cuda_free: CudaFreeFn,
}

unsafe impl Send for GpuBuf {}
unsafe impl Sync for GpuBuf {}

impl GpuBuf {
    #[must_use]
    pub fn as_f32_ptr(&self) -> *const f32 {
        self.ptr.cast::<f32>()
    }

    #[must_use]
    pub fn as_mut_f32_ptr(&mut self) -> *mut f32 {
        self.ptr.cast::<f32>()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.cuda_free)(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

unsafe fn open_first(candidates: &[&str]) -> Option<*mut c_void> {
    for path in candidates {
        if let Ok(c) = CString::new(*path) {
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

impl CudaBlas {
    /// Attempts to load `libcudart` and `libcublas` at runtime. Returns `None` on CPU-only hosts.
    pub fn try_load() -> Option<Self> {
        unsafe {
            let cudart = open_first(&[
                "/usr/local/cuda/lib64/libcudart.so.13",
                "/usr/local/cuda/lib64/libcudart.so.12",
                "/usr/local/cuda/lib64/libcudart.so",
                "libcudart.so.13",
                "libcudart.so.12",
                "libcudart.so",
            ])?;
            let cublas = open_first(&[
                "/usr/local/cuda/lib64/libcublas.so.13",
                "/usr/local/cuda/lib64/libcublas.so.12",
                "/usr/local/cuda/lib64/libcublas.so",
                "libcublas.so.13",
                "libcublas.so.12",
                "libcublas.so",
            ])?;

            let cuda_malloc: CudaMallocFn = load_sym(cudart, c"cudaMalloc")?;
            let cuda_free: CudaFreeFn = load_sym(cudart, c"cudaFree")?;
            let cuda_memcpy: CudaMemcpyFn = load_sym(cudart, c"cudaMemcpy")?;
            let cuda_sync: CudaSyncFn = load_sym(cudart, c"cudaDeviceSynchronize")?;
            let cublas_create: CublasCreateFn = load_sym(cublas, c"cublasCreate_v2")?;
            let cublas_destroy: CublasDestroyFn = load_sym(cublas, c"cublasDestroy_v2")?;
            let cublas_sgemm: CublasSgemmFn = load_sym(cublas, c"cublasSgemm_v2")?;

            let mut handle: *mut c_void = ptr::null_mut();
            if cublas_create(&raw mut handle) != 0 || handle.is_null() {
                return None;
            }

            Some(Self {
                _cudart_lib: cudart,
                _cublas_lib: cublas,
                handle,
                cuda_malloc,
                cuda_free,
                cuda_memcpy,
                cuda_sync,
                cublas_destroy,
                cublas_sgemm,
            })
        }
    }

    pub fn alloc_f32(&self, len: usize) -> Option<GpuBuf> {
        let mut ptr: *mut c_void = ptr::null_mut();
        let bytes = len.checked_mul(4)?;
        let rc = unsafe { (self.cuda_malloc)(&raw mut ptr, bytes) };
        if rc != 0 || ptr.is_null() {
            return None;
        }
        Some(GpuBuf {
            ptr,
            len,
            cuda_free: self.cuda_free,
        })
    }

    pub fn upload_f32(&self, src: &[f32]) -> Option<GpuBuf> {
        let mut buf = self.alloc_f32(src.len())?;
        self.copy_h2d(src, &mut buf)?;
        Some(buf)
    }

    pub fn copy_h2d(&self, src: &[f32], dst: &mut GpuBuf) -> Option<()> {
        if src.len() > dst.len {
            return None;
        }
        let rc = unsafe {
            (self.cuda_memcpy)(
                dst.ptr,
                src.as_ptr().cast(),
                src.len() * 4,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        };
        (rc == 0).then_some(())
    }

    pub fn copy_d2h(&self, src: &GpuBuf, dst: &mut [f32]) -> Option<()> {
        if dst.len() > src.len {
            return None;
        }
        let rc = unsafe {
            (self.cuda_memcpy)(
                dst.as_mut_ptr().cast(),
                src.ptr,
                dst.len() * 4,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        };
        (rc == 0).then_some(())
    }

    /// Computes row-major `C [m, n] = A [m, k] @ B [k, n]` on GPU.
    pub fn sgemm_rm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &GpuBuf,
        b: &GpuBuf,
        c: &mut GpuBuf,
    ) -> bool {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        // Row-major C = A @ B  <==>  Col-major C^T [n, m] = B^T [n, k] @ A^T [k, m]
        let rc = unsafe {
            (self.cublas_sgemm)(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &raw const alpha,
                b.as_f32_ptr(),
                n as c_int,
                a.as_f32_ptr(),
                k as c_int,
                &raw const beta,
                c.as_mut_f32_ptr(),
                n as c_int,
            )
        };
        if rc != 0 {
            return false;
        }
        unsafe { (self.cuda_sync)() == 0 }
    }

    /// Computes row-major `C [m, n] = A [m, k] @ B^T [k, n]` where `B` is row-major `[n, k]`.
    pub fn sgemm_rm_bt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        a: &GpuBuf,
        b: &GpuBuf,
        c: &mut GpuBuf,
    ) -> bool {
        let alpha = 1.0f32;
        let beta = 0.0f32;
        // Row-major C = A @ B^T  <==>  Col-major C^T [n, m] = (B^T)^T [n, k] @ A^T [k, m]
        // Since B is row-major [n, k], in col-major B is [k, n] with lda = k -> OP_T gives [n, k].
        let rc = unsafe {
            (self.cublas_sgemm)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n as c_int,
                m as c_int,
                k as c_int,
                &raw const alpha,
                b.as_f32_ptr(),
                k as c_int,
                a.as_f32_ptr(),
                k as c_int,
                &raw const beta,
                c.as_mut_f32_ptr(),
                n as c_int,
            )
        };
        if rc != 0 {
            return false;
        }
        unsafe { (self.cuda_sync)() == 0 }
    }
}

impl Drop for CudaBlas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.cublas_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cublas_sgemm_matches_cpu_when_cuda_present() {
        let Some(blas) = CudaBlas::try_load() else {
            return; // CPU-only host
        };
        let (m, k, n) = (4usize, 6usize, 5usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32) * 0.07 - 0.5).collect();

        let da = blas.upload_f32(&a).unwrap();
        let db = blas.upload_f32(&b).unwrap();
        let mut dc = blas.alloc_f32(m * n).unwrap();
        assert!(blas.sgemm_rm(m, n, k, &da, &db, &mut dc));
        let mut out = vec![0.0f32; m * n];
        blas.copy_d2h(&dc, &mut out).unwrap();

        for i in 0..m {
            for j in 0..n {
                let mut ref_v = 0.0f32;
                for p in 0..k {
                    ref_v += a[i * k + p] * b[p * n + j];
                }
                assert!((out[i * n + j] - ref_v).abs() < 1e-4);
            }
        }

        // Also verify A [m, r] @ B^T [r, d] where B is [d, r]
        let (r, d) = (5usize, 6usize);
        let a2: Vec<f32> = (0..m * r).map(|i| (i as f32) * 0.13 - 0.8).collect();
        let b2: Vec<f32> = (0..d * r).map(|i| (i as f32) * 0.05 - 0.4).collect();
        let da2 = blas.upload_f32(&a2).unwrap();
        let db2 = blas.upload_f32(&b2).unwrap();
        let mut dc2 = blas.alloc_f32(m * d).unwrap();
        assert!(blas.sgemm_rm_bt(m, d, r, &da2, &db2, &mut dc2));
        let mut out2 = vec![0.0f32; m * d];
        blas.copy_d2h(&dc2, &mut out2).unwrap();
        for i in 0..m {
            for j in 0..d {
                let mut ref_v = 0.0f32;
                for p in 0..r {
                    ref_v += a2[i * r + p] * b2[j * r + p];
                }
                assert!((out2[i * d + j] - ref_v).abs() < 1e-4);
            }
        }
    }
}
