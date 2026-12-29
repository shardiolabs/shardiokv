//! Standalone Rust external KV-cache storage, compression, and isolation daemon.

pub mod arena;
pub mod codecs;
pub mod cuda_blas;
pub mod cuda_ipc;
pub mod kvtc;
pub mod peer;
pub mod server;
pub use shardiokv_ipc as shm;
pub mod sparse;

pub use arena::{ArenaConfig, ArenaError, KvArena};
pub use codecs::{
    Fp8E4m3RustCodec, TurboQuant25RustCodec, TurboQuant35RustCodec, decode_with_codec,
    encode_with_codec,
};
pub use cuda_blas::CudaBlas;
pub use cuda_ipc::CudaIpcPool;
pub use kvtc::{KvtcCalibration, KvtcPerLayerRustCodec};
pub use peer::{PeerMetricsSnapshot, PeerPool, PeerServer, PeerTlsConfig};
pub use server::{DaemonConfig, ShardioKvServer};
pub use shm::{MappedPool, ShmError};
pub use sparse::SparseSessionStore;
