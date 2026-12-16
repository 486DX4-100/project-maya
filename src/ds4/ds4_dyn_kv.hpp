// src/ds4/ds4_dyn_kv.hpp - DS4_DYN_KV elastic tiering & zero-fragmentation top-down compaction helpers.
// Pure CPU logic shared by src/ds4/ds4_model.cu and tests/ds4_dyn_kv_test.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace maya::ds4 {

/// Compute the elastic context capacity tier for `need` tokens:
/// starts at clamp(init_cap, 8192, max_context) and doubles until >= need (clamped to max_context).
inline int64_t dyn_kv_tier(int64_t need, int64_t init_cap, int64_t max_context) {
    if (max_context <= 0) return 0;
    const int64_t lo = std::min<int64_t>(8192, max_context);
    const int64_t init = std::clamp(init_cap, lo, max_context);
    int64_t cap = init;
    while (cap < need && cap < max_context) {
        if (cap > max_context / 2) {
            cap = max_context;
            break;
        }
        cap *= 2;
    }
    return cap;
}

/// Move [src_off, src_off + len) upward to [dst_off, dst_off + len) where dst_off > src_off.
/// When the ranges overlap (len > dst_off - src_off), copies high-to-low in strips of gap = dst_off - src_off
/// so each strip lands strictly above yet-uncopied source bytes.
template <class CopyFn>
inline void dyn_kv_move_up_strips(size_t dst_off, size_t src_off, size_t len, CopyFn&& copy_fn) {
    if (len == 0 || dst_off <= src_off) return;
    const size_t gap = dst_off - src_off;
    if (gap >= len) {
        copy_fn(dst_off, src_off, len);
        return;
    }
    size_t rem = len;
    while (rem > 0) {
        const size_t chunk = std::min(rem, gap);
        rem -= chunk;
        copy_fn(dst_off + rem, src_off + rem, chunk);
    }
}

/// Pure top-down compacted block tracker (mirrors Dev::tail KV allocation on each GPU).
struct DynKvBlock {
    int seq = -1;
    size_t off = 0;
    size_t bytes = 0;
};

struct DynKvArenaModel {
    size_t tail_bytes = 0;
    size_t floor = 0;
    std::vector<DynKvBlock> blocks;   // packed top-down from tail_bytes

    explicit DynKvArenaModel(size_t total = 0) : tail_bytes(total), floor(total) {}

    int find(int seq) const {
        for (size_t i = 0; i < blocks.size(); ++i)
            if (blocks[i].seq == seq) return (int) i;
        return -1;
    }

    /// Acquire a new block of `bytes` at the bottom of the active top-down stack.
    bool acquire(int seq, size_t bytes, size_t& out_off) {
        if (seq < 0 || find(seq) >= 0 || bytes > floor) return false;
        floor -= bytes;
        blocks.push_back({seq, floor, bytes});
        out_off = floor;
        return true;
    }

    /// Release `seq` and shift all blocks below it upward by `old.bytes` using `copy_fn(dst_off, src_off, len)`.
    template <class CopyFn>
    bool release(int seq, CopyFn&& copy_fn) {
        const int idx = find(seq);
        if (idx < 0) return false;
        const size_t old_off = blocks[(size_t) idx].off;
        const size_t old_bytes = blocks[(size_t) idx].bytes;
        const size_t below_len = old_off - floor;
        if (below_len > 0) dyn_kv_move_up_strips(floor + old_bytes, floor, below_len, std::forward<CopyFn>(copy_fn));
        blocks.erase(blocks.begin() + idx);
        for (size_t i = (size_t) idx; i < blocks.size(); ++i) blocks[i].off += old_bytes;
        floor += old_bytes;
        return true;
    }

    /// Recompute contiguous top-down offsets for `blocks` from `tail_bytes`.
    size_t tight_floor() const {
        size_t f = tail_bytes;
        for (const DynKvBlock& b : blocks) f -= b.bytes;
        return f;
    }
};

}  // namespace maya::ds4
