//! Native release benchmark comparing 2-level B=64 Super-Box Branch-and-Bound
//! against exhaustive B=16 DC-Box leaf scan from 64K up to 1,048,576 tokens (65,536 blocks).
//!
//! Run with:
//!   cargo run --release -p shardiokv-core --example bench_superbox

use std::time::Instant;

use shardiokv_core::DcBoxIndex;

fn lcg_f32(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits * 2.0 - 1.0
}

fn bench_context(tokens: usize, dim: usize, block_size: usize, top_ub: usize, n_queries: usize) {
    let n_blocks = tokens / block_size;
    let mut rng = 0x5A17_CAFE_u64 ^ (tokens as u64);
    let mut idx = DcBoxIndex::new(dim, block_size).unwrap();

    // Generate realistic topic-drifting keys (semantic locality across contiguous blocks,
    // matching real LLM KV trajectories) plus 4 planted needles scattered across the context.
    let mut topic = vec![0.0f32; dim];
    let needle_positions = [
        n_blocks / 7,
        (n_blocks * 3) / 7,
        (n_blocks * 5) / 7,
        n_blocks - 11,
    ];
    let mut needles: Vec<Vec<f32>> = Vec::new();
    for (ni, _) in needle_positions.iter().enumerate() {
        let mut v = vec![0.0f32; dim];
        for (d, slot) in v.iter_mut().enumerate() {
            *slot = if (d + ni * 7) % 3 == 0 {
                3.2
            } else if (d + ni * 5) % 2 == 0 {
                -2.8
            } else {
                0.4
            };
        }
        needles.push(v);
    }

    let t_build = Instant::now();
    let mut block_keys = vec![0.0f32; block_size * dim];
    for b in 0..n_blocks {
        if b % 16 == 0 {
            for t in &mut topic {
                *t = lcg_f32(&mut rng) * 0.65;
            }
        }
        for tok in 0..block_size {
            let row = &mut block_keys[tok * dim..(tok + 1) * dim];
            for (d, slot) in row.iter_mut().enumerate() {
                *slot = topic[d] + lcg_f32(&mut rng) * 0.18;
            }
        }
        if let Some(pos) = needle_positions.iter().position(|&p| p == b) {
            block_keys[7 * dim..8 * dim].copy_from_slice(&needles[pos]);
        }
        idx.push_f32_block(&block_keys, (b * block_size) as u32)
            .unwrap();
    }
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    // Build queries: mix of planted-needle queries + realistic topic-correlated queries
    let mut queries: Vec<Vec<f32>> = Vec::with_capacity(n_queries);
    for qi in 0..n_queries {
        if qi < needles.len() {
            queries.push(needles[qi].clone());
        } else {
            let mut q = vec![0.0f32; dim];
            for slot in &mut q {
                *slot = lcg_f32(&mut rng) * 1.4;
            }
            queries.push(q);
        }
    }

    // Verify 100% exact Top-UB equivalence before timing
    let mut needle_hits = 0usize;
    for (qi, q) in queries.iter().enumerate() {
        let exact = idx.select_candidates_exhaustive(q, top_ub, 0).unwrap();
        let (fast, _) = idx.select_candidates_with_stats(q, top_ub, 0).unwrap();
        assert_eq!(
            fast, exact,
            "Super-Box B&B mismatch at tokens={tokens} query={qi}"
        );
        if qi < needles.len() && fast[0] == needle_positions[qi] {
            needle_hits += 1;
        }
    }

    // Benchmark exhaustive flat B=16 scan (top_ub + top_mid=0)
    let t_ex = Instant::now();
    for q in &queries {
        let _ = std::hint::black_box(idx.select_candidates_exhaustive(q, top_ub, 0).unwrap());
    }
    let ex_us = (t_ex.elapsed().as_secs_f64() * 1e6) / (n_queries as f64);

    // Benchmark 2-level B=64 Super-Box B&B (top_ub + top_mid=0)
    let t_sb = Instant::now();
    let mut total_leaf_evals = 0usize;
    for q in &queries {
        let (res, evals) = idx.select_candidates_with_stats(q, top_ub, 0).unwrap();
        total_leaf_evals += evals;
        let _ = std::hint::black_box(res);
    }
    let sb_us = (t_sb.elapsed().as_secs_f64() * 1e6) / (n_queries as f64);

    // Also measure needle-query-only leaf pruning
    let mut needle_leaf_evals = 0usize;
    let t_sb_n = Instant::now();
    for nq in &needles {
        let (res, evals) = idx.select_candidates_with_stats(nq, 1, 0).unwrap();
        needle_leaf_evals += evals;
        let _ = std::hint::black_box(res);
    }
    let sb_needle_us = (t_sb_n.elapsed().as_secs_f64() * 1e6) / (needles.len() as f64);

    let avg_leaf_evals = total_leaf_evals as f64 / n_queries as f64;
    let leaf_pruned_pct = 100.0 * (1.0 - avg_leaf_evals / n_blocks as f64);
    let needle_pruned_pct =
        100.0 * (1.0 - (needle_leaf_evals as f64 / needles.len() as f64) / n_blocks as f64);
    let speedup = ex_us / sb_us;
    let needle_speedup = ex_us / sb_needle_us;

    println!(
        "{:>9} tok ({:>5} blks) | build {:>6.1}ms | flat {:>7.1}us | superbox {:>6.1}us ({:.2}x, {:.1}% leaves pruned) | needle {:>6.1}us ({:.2}x, {:.2}% pruned, {}/{} hits)",
        tokens,
        n_blocks,
        build_ms,
        ex_us,
        sb_us,
        speedup,
        leaf_pruned_pct,
        sb_needle_us,
        needle_speedup,
        needle_pruned_pct,
        needle_hits,
        needles.len(),
    );
}

fn main() {
    println!(
        "=== Shardio KV 2-Level B=64 Super-Box vs Flat B=16 DC-Box (dim=128, exact Top-UB verified) ==="
    );
    for &tokens in &[65_536usize, 262_144, 524_288, 1_048_576] {
        bench_context(tokens, 128, 16, 4, 32);
    }
}
