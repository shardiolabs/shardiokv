# Status: NVMe L2 parallelism/throughput, daemon RSS control, and multi-step chunked prefill — 2026-12-28 (branch `feat/memory-nvme-chunked-prefill`)

Hardened memory bounds, NVMe L2 spillover/read throughput, and vLLM multi-step prefill caching:

1. **Lock-free parallel NVMe L2 reads in `StartLoad` (`crates/shardiokv-daemon/src/server.rs`):** Replaced serial `arena.get()` calls inside the daemon state mutex with `plan_read()` under the lock, parallel Rayon `execute_l2_read()` off the lock, and `complete_l2_read()` accounting (preserving corruption eviction and peer fallback).
2. **NVMe spill throughput & Linux page-cache/RSS discipline (`crates/shardiokv-daemon/src/arena.rs`, `shardiokv-core/src/wire.rs`, `main.rs`):**
   - Ephemeral L2 overflow (`--l2-dir` without `--l2-durable`) uses non-blocking `sync_file_range(SYNC_FILE_RANGE_WRITE)` + `POSIX_FADV_DONTNEED` instead of blocking per-chunk `fdatasync`.
   - Durable L2 (`--l2-durable`) keeps per-chunk `.skv` `sync_data` + `POSIX_FADV_DONTNEED` and immediate `sync_data` on `WalOp::Del` revocations, while removing redundant per-chunk directory/WAL `fsync` barriers during steady-state spills (directory and snapshot `fsync` run on compaction and clean shutdown; startup recovery verifies `.skv` existence, length, and BLAKE3).
   - Added throttled Linux glibc `malloc_trim(0)` after L1 spillover, eviction, or purge frees heap memory, expired `pinned_until` lease pruning, and `process_rss_bytes`, `l2_spills_total`, and `l2_reads_total` metrics in `ShardioKvMetrics` and `shardiokv status`.
3. **Multi-step chunked prefill & `PP >= 2` microbatch caching + leak-free cleanup (`python/shardiokv_vllm/connector.py`):**
   - `build_connector_meta` now bounds each step's saved range by `num_scheduled_tokens` and continues saving subsequent chunks across `scheduled_cached_reqs` until the full prompt is cached, then pops the request so decode steps incur zero overhead.
   - Added `_clear_req_state` cleanup on `finished_req_ids`, `preempted_req_ids`, `request_finished`, and `request_finished_all_groups`, plus bounded caps on per-request scheduler maps.

# Release note: Performance

- **Parallel lock-free NVMe L2 loads and faster L2 spillover:** Local `StartLoad` now executes L2 NVMe reads in parallel outside the daemon state lock, ephemeral L2 spillover avoids per-chunk `fdatasync` stalls while advising `POSIX_FADV_DONTNEED` to keep OS page cache flat, and durable L2 removes redundant per-chunk directory/WAL fsyncs during steady-state spills while preserving crash-verified `.skv` files and synchronous `Del` revocations.
- **Tighter daemon RSS control and observability:** Added throttled Linux glibc heap trimming (`malloc_trim(0)`) after L1 spillover/eviction/purge, expired read-lease pruning, and `process_rss_bytes`, `l2_spills_total`, and `l2_reads_total` counters in `shardiokv status`.
- **Full prompt caching under vLLM chunked prefill and `PP >= 2` microbatches:** `ShardioKVConnector` now tracks multi-step prefills across `scheduled_cached_reqs` (caching 100% of long prompts under default `--max-num-batched-tokens 2048` and multi-microbatch `PP >= 2`) and cleans up all per-request scheduler state on completion, abort, or preemption.
