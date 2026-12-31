//! Zero-copy `memfd` shared-memory pool mapping and `SCM_RIGHTS` UDS fd passing.

use std::io;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::ptr::NonNull;
use std::slice;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ShmError {
    #[error("shared-memory mapping length must be > 0")]
    ZeroLength,
    #[error("shared-memory fd size {actual} is smaller than requested {requested}")]
    TruncatedPool { actual: u64, requested: usize },
    #[error("mmap failed: {0}")]
    Mmap(io::Error),
    #[error("slot {slot_id} (stride {slot_bytes}) exceeds mapped pool length {pool_len}")]
    SlotOutOfBounds {
        slot_id: u32,
        slot_bytes: usize,
        pool_len: usize,
    },
    #[error("UDS I/O error: {0}")]
    Io(#[from] io::Error),
}

/// Safe `mmap`-backed shared memory slab received from an inference engine via `SCM_RIGHTS`.
pub struct MappedPool {
    ptr: NonNull<u8>,
    len: usize,
    backing_id: (u64, u64),
    _fd: OwnedFd,
}

// SAFETY: Concurrent access is synchronized by the daemon's pool map lock, explicit
// RPC barriers (`wait_all_prefetches`), and pairwise-disjoint slot range verification.
unsafe impl Send for MappedPool {}
unsafe impl Sync for MappedPool {}

impl MappedPool {
    /// Maps an owned file descriptor (`memfd` or shared file) read-write after validating its
    /// actual backing size via `fstat` so undersized descriptors can never trigger `SIGBUS`.
    pub fn from_fd(fd: OwnedFd, byte_len: usize) -> Result<Self, ShmError> {
        if byte_len == 0 {
            return Err(ShmError::ZeroLength);
        }
        let mut stat: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(fd.as_raw_fd(), &raw mut stat) };
        if rc != 0 {
            return Err(ShmError::Io(io::Error::last_os_error()));
        }
        let actual = u64::try_from(stat.st_size).unwrap_or(0);
        if actual < byte_len as u64 {
            return Err(ShmError::TruncatedPool {
                actual,
                requested: byte_len,
            });
        }
        // SAFETY: `fd` is valid, owned, and `fstat` confirmed backing length >= `byte_len`.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                byte_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(ShmError::Mmap(io::Error::last_os_error()));
        }
        #[cfg(target_os = "linux")]
        unsafe {
            // Exclude KV transfer slabs from core dumps even when core_pattern is a pipe.
            let _ = libc::madvise(raw, byte_len, libc::MADV_DONTDUMP);
        }
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| ShmError::Mmap(io::Error::other("null mmap")))?;
        #[allow(clippy::unnecessary_cast)]
        let backing_id = (stat.st_dev as u64, stat.st_ino as u64);
        Ok(Self {
            ptr,
            len: byte_len,
            backing_id,
            _fd: fd,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Unique base address of this mapping.
    #[must_use]
    pub fn base_addr(&self) -> usize {
        self.ptr.as_ptr() as usize
    }

    /// Backing file identity `(st_dev, st_ino)` for physical alias detection across duplicate
    /// mappings of the same `memfd`.
    #[must_use]
    pub fn backing_id(&self) -> (u64, u64) {
        self.backing_id
    }

    /// Validates all `slot_ids` are within bounds and returns `Some((start, end))` when they
    /// form a non-empty strictly contiguous ascending slot range `[s0, s0+1, ...]`.
    pub fn contiguous_slot_range(
        &self,
        slot_ids: &[u32],
        slot_bytes: usize,
    ) -> Result<Option<(usize, usize)>, ShmError> {
        if slot_ids.is_empty() || slot_bytes == 0 {
            return Ok(None);
        }
        let mut contiguous = true;
        let first = slot_ids[0];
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
            if contiguous && first.checked_add(i as u32) != Some(slot_id) {
                contiguous = false;
            }
        }
        if contiguous {
            let start = (first as usize) * slot_bytes;
            let end = start + slot_ids.len() * slot_bytes;
            Ok(Some((start, end)))
        } else {
            Ok(None)
        }
    }

    /// Returns a mutable slice over `[start, end)` inside the `mmap`.
    ///
    /// # Safety
    /// Caller must ensure no concurrent read or write aliases `[start, end)` across threads.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn disjoint_range_mut(
        &self,
        start: usize,
        end: usize,
    ) -> Result<&mut [u8], ShmError> {
        if start > end || end > self.len {
            return Err(ShmError::SlotOutOfBounds {
                slot_id: 0,
                slot_bytes: end.saturating_sub(start),
                pool_len: self.len,
            });
        }
        // SAFETY: `self.ptr` is valid for `self.len` bytes and caller guarantees exclusive access
        // to `[start, end)`.
        Ok(unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().add(start), end - start) })
    }

    /// Reads concatenated slot payloads into a contiguous buffer (bounds-checked).
    /// Slices strictly per slot (never aliasing unrelated slots in the mapping).
    pub fn gather_slots(&self, slot_ids: &[u32], slot_bytes: usize) -> Result<Vec<u8>, ShmError> {
        if let Some((start, end)) = self.contiguous_slot_range(slot_ids, slot_bytes)? {
            // SAFETY: `[start, end)` is within `self.len` and no concurrent write aliases these slots.
            let region =
                unsafe { slice::from_raw_parts(self.ptr.as_ptr().add(start), end - start) };
            return Ok(region.to_vec());
        }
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
        let mut out = Vec::with_capacity(total);
        for &slot_id in slot_ids {
            let start = (slot_id as usize) * slot_bytes;
            // SAFETY: `[start, start + slot_bytes)` was validated against `self.len` above.
            let slot_slice =
                unsafe { slice::from_raw_parts(self.ptr.as_ptr().add(start), slot_bytes) };
            out.extend_from_slice(slot_slice);
        }
        Ok(out)
    }

    /// Scatters a contiguous decoded buffer back into the requested `slot_ids`.
    ///
    /// # Safety
    /// Caller must hold exclusive write synchronization over the targeted slots in this mapping
    /// (for example, the daemon state lock with no concurrent direct-memfd readers/writers).
    pub unsafe fn scatter_slots_locked(
        &self,
        slot_ids: &[u32],
        slot_bytes: usize,
        src: &[u8],
    ) -> Result<(), ShmError> {
        if let Some((start, end)) = self.contiguous_slot_range(slot_ids, slot_bytes)? {
            let need = end - start;
            if src.len() < need {
                return Err(ShmError::TruncatedPool {
                    actual: src.len() as u64,
                    requested: need,
                });
            }
            // SAFETY: Caller holds exclusive pool write lock and `end <= self.len`.
            unsafe {
                let dst = slice::from_raw_parts_mut(self.ptr.as_ptr().add(start), need);
                dst.copy_from_slice(&src[..need]);
            }
            return Ok(());
        }
        let total = slot_ids.len().saturating_mul(slot_bytes);
        if src.len() < total {
            return Err(ShmError::TruncatedPool {
                actual: src.len() as u64,
                requested: total,
            });
        }
        for (idx, &slot_id) in slot_ids.iter().enumerate() {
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
            let src_off = idx * slot_bytes;
            // SAFETY: Caller holds exclusive pool write lock and `end <= self.len`.
            unsafe {
                let dst = slice::from_raw_parts_mut(self.ptr.as_ptr().add(start), slot_bytes);
                dst.copy_from_slice(&src[src_off..src_off + slot_bytes]);
            }
        }
        Ok(())
    }

    /// Scatters a contiguous decoded buffer back into the requested `slot_ids` (bounds-checked).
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
        // SAFETY: `self.ptr` is exclusively mutably borrowed and valid for `self.len` bytes.
        let slab = unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) };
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
            slab[start..end].copy_from_slice(&src[i * slot_bytes..(i + 1) * slot_bytes]);
        }
        Ok(())
    }
}

impl Drop for MappedPool {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by `mmap` with length `self.len`.
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

/// Checks Linux `SO_PEERCRED` so only processes running under the daemon's own UID can connect.
pub fn verify_peer_uid(stream: &UnixStream) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let mut cred = libc::ucred {
            pid: 0,
            uid: 0,
            gid: 0,
        };
        let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        // SAFETY: `cred` and `len` match `SO_PEERCRED` ABI on Linux.
        let rc = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&raw mut cred).cast(),
                &raw mut len,
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        let my_uid = unsafe { libc::geteuid() };
        if cred.uid != my_uid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("peer uid {} != daemon uid {my_uid}", cred.uid),
            ));
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = stream;
    Ok(())
}

/// Receives a length-prefixed frame (`u32 LE` + payload) plus an optional `SCM_RIGHTS` file descriptor.
pub fn recv_frame_with_fd(
    stream: &UnixStream,
    max_frame_bytes: usize,
) -> io::Result<Option<(Vec<u8>, Option<OwnedFd>)>> {
    let mut header = [0u8; 4];
    let (n, fd) = recv_chunk_with_fd(stream.as_raw_fd(), &mut header)?;
    if n == 0 {
        return Ok(None);
    }
    let mut filled = n;
    while filled < 4 {
        let (m, _) = recv_chunk_with_fd(stream.as_raw_fd(), &mut header[filled..])?;
        if m == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated frame header",
            ));
        }
        filled += m;
    }

    let len = u32::from_le_bytes(header) as usize;
    if len == 0 || len > max_frame_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid frame length {len} (max {max_frame_bytes})"),
        ));
    }

    let mut payload = vec![0u8; len];
    let mut got = 0usize;
    let mut attached_fd = fd;
    while got < len {
        let (m, maybe_fd) = recv_chunk_with_fd(stream.as_raw_fd(), &mut payload[got..])?;
        if attached_fd.is_none() {
            attached_fd = maybe_fd;
        }
        if m == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated frame body",
            ));
        }
        got += m;
    }

    Ok(Some((payload, attached_fd)))
}

/// Sends a length-prefixed frame (`u32 LE` + payload) optionally attaching one fd via `SCM_RIGHTS`.
pub fn send_frame_with_fd(
    stream: &UnixStream,
    payload: &[u8],
    fd: Option<RawFd>,
) -> io::Result<()> {
    let len = u32::try_from(payload.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
    let mut framed = Vec::with_capacity(4 + payload.len());
    framed.extend_from_slice(&len.to_le_bytes());
    framed.extend_from_slice(payload);

    let mut sent = 0usize;
    let mut fd_to_send = fd;
    while sent < framed.len() {
        let n = send_chunk_with_fd(stream.as_raw_fd(), &framed[sent..], fd_to_send.take())?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "short write on UDS",
            ));
        }
        sent += n;
    }
    Ok(())
}

fn recv_chunk_with_fd(sock: RawFd, buf: &mut [u8]) -> io::Result<(usize, Option<OwnedFd>)> {
    let mut iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    // Size control buffer for up to 16 fds so we can drain and close any unexpected extra fds.
    const MAX_CTRL_FDS: usize = 16;
    let cmsg_space =
        unsafe { libc::CMSG_SPACE((MAX_CTRL_FDS * std::mem::size_of::<RawFd>()) as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];

    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_space as _;

    #[cfg(target_os = "linux")]
    let flags = libc::MSG_CMSG_CLOEXEC;
    #[cfg(not(target_os = "linux"))]
    let flags = 0;

    let n = unsafe { libc::recvmsg(sock, &raw mut msg, flags) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }

    let mut received_fd: Option<OwnedFd> = None;
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&raw const msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let data_ptr = libc::CMSG_DATA(cmsg);
                let header_len = libc::CMSG_LEN(0) as usize;
                let total_len = (*cmsg).cmsg_len as usize;
                let data_len = total_len.saturating_sub(header_len);
                let fd_count = data_len / std::mem::size_of::<RawFd>();
                for i in 0..fd_count {
                    let mut raw_fd: RawFd = -1;
                    std::ptr::copy_nonoverlapping(
                        data_ptr.add(i * std::mem::size_of::<RawFd>()),
                        (&raw mut raw_fd).cast::<u8>(),
                        std::mem::size_of::<RawFd>(),
                    );
                    if raw_fd >= 0 {
                        let owned = OwnedFd::from_raw_fd(raw_fd);
                        if received_fd.is_none() {
                            received_fd = Some(owned);
                        }
                        // Extra fds are dropped immediately via `OwnedFd` (preventing fd leaks).
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&raw const msg, cmsg);
        }
    }

    Ok((n as usize, received_fd))
}

fn send_chunk_with_fd(sock: RawFd, buf: &[u8], fd: Option<RawFd>) -> io::Result<usize> {
    let mut iov = libc::iovec {
        iov_base: buf.as_ptr().cast_mut().cast(),
        iov_len: buf.len(),
    };
    let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) } as usize;
    let mut cmsg_buf = vec![0u8; cmsg_space];

    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &raw mut iov;
    msg.msg_iovlen = 1;

    if let Some(raw_fd) = fd {
        msg.msg_control = cmsg_buf.as_mut_ptr().cast();
        msg.msg_controllen = cmsg_space as _;
        unsafe {
            let cmsg = libc::CMSG_FIRSTHDR(&raw const msg);
            (*cmsg).cmsg_level = libc::SOL_SOCKET;
            (*cmsg).cmsg_type = libc::SCM_RIGHTS;
            (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
            std::ptr::copy_nonoverlapping(
                (&raw const raw_fd).cast::<u8>(),
                libc::CMSG_DATA(cmsg),
                std::mem::size_of::<RawFd>(),
            );
        }
    }

    let n = unsafe { libc::sendmsg(sock, &raw const msg, 0) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(n as usize)
}
