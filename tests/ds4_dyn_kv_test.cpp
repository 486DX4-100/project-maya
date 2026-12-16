// ds4_dyn_kv_test: DS4_DYN_KV elastic tiering, overlapping strip compaction, middle-block release & grow
// (src/ds4/ds4_dyn_kv.hpp; CPU only, no GPU required).
// Build: g++ -std=c++17 -O2 -I src/ds4 tests/ds4_dyn_kv_test.cpp
#include "ds4_dyn_kv.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

uint8_t pattern_byte(int seq, size_t idx) {
    return (uint8_t) (((uint64_t) (seq + 17) * 1315423911ULL ^ (uint64_t) idx * 2654435761ULL) & 0xFFU);
}

void fill_pattern(std::vector<uint8_t>& buf, size_t off, size_t len, int seq) {
    for (size_t i = 0; i < len; ++i) buf[off + i] = pattern_byte(seq, i);
}

bool check_pattern(const std::vector<uint8_t>& buf, size_t off, size_t len, int seq) {
    for (size_t i = 0; i < len; ++i)
        if (buf[off + i] != pattern_byte(seq, i)) return false;
    return true;
}

}  // namespace

int main() {
    using namespace maya::ds4;

    // 1. Elastic tiering & clamping (64K -> 128K -> 256K -> 512K -> 1M)
    {
        constexpr int64_t kInit = 65536;
        constexpr int64_t kMax = 1048576;
        CHECK(dyn_kv_tier(0, kInit, kMax) == 65536);
        CHECK(dyn_kv_tier(1, kInit, kMax) == 65536);
        CHECK(dyn_kv_tier(65536, kInit, kMax) == 65536);
        CHECK(dyn_kv_tier(65537, kInit, kMax) == 131072);
        CHECK(dyn_kv_tier(131072, kInit, kMax) == 131072);
        CHECK(dyn_kv_tier(131073, kInit, kMax) == 262144);
        CHECK(dyn_kv_tier(262145, kInit, kMax) == 524288);
        CHECK(dyn_kv_tier(524289, kInit, kMax) == 1048576);
        CHECK(dyn_kv_tier(1048576, kInit, kMax) == 1048576);
        CHECK(dyn_kv_tier(2097152, kInit, kMax) == 1048576);

        // Clamp lower bound to 8192 (or max_context if smaller), and handle non-power-of-two ceiling
        CHECK(dyn_kv_tier(100, 1024, 1048576) == 8192);
        CHECK(dyn_kv_tier(10000, 1024, 1048576) == 16384);
        CHECK(dyn_kv_tier(100, 65536, 4096) == 4096);
        CHECK(dyn_kv_tier(262145, 65536, 300000) == 300000);
        CHECK(dyn_kv_tier(100, 65536, 0) == 0);
    }

    // 2. Overlapping strip compaction helper: len > gap, exact non-overlapping memcpy per strip
    for (size_t gap : {size_t(1), size_t(7), size_t(64), size_t(256), size_t(1200)}) {
        const size_t src = 128;
        const size_t len = 1000;
        const size_t dst = src + gap;
        std::vector<uint8_t> buf(dst + len + 64, 0xA5);
        fill_pattern(buf, src, len, 42);
        dyn_kv_move_up_strips(dst, src, len, [&](size_t d, size_t s, size_t n) {
            CHECK(n <= gap);
            std::memcpy(buf.data() + d, buf.data() + s, n);
        });
        CHECK(check_pattern(buf, dst, len, 42));
        for (size_t i = 0; i < src; ++i) CHECK(buf[i] == 0xA5);
        for (size_t i = dst + len; i < buf.size(); ++i) CHECK(buf[i] == 0xA5);
    }

    // 3. Top-down arena: acquire, out-of-order middle release with overlapping shift, and full drain
    {
        constexpr size_t kTail = 4096;
        std::vector<uint8_t> mem(kTail, 0x5A);
        DynKvArenaModel arena(kTail);
        const auto copy_fn = [&](size_t d, size_t s, size_t n) {
            std::memcpy(mem.data() + d, mem.data() + s, n);
        };

        size_t o1 = 0, o2 = 0, o3 = 0, o4 = 0;
        CHECK(arena.acquire(1, 256, o1) && o1 == 3840);
        CHECK(arena.acquire(2, 1024, o2) && o2 == 2816);
        CHECK(arena.acquire(3, 512, o3) && o3 == 2304);
        CHECK(arena.acquire(4, 768, o4) && o4 == 1536);
        CHECK(arena.floor == 1536);
        CHECK(arena.floor == arena.tight_floor());

        fill_pattern(mem, o1, 256, 1);
        fill_pattern(mem, o2, 1024, 2);
        fill_pattern(mem, o3, 512, 3);
        fill_pattern(mem, o4, 768, 4);

        // Release seq 2 (below_len = 1280 > old_bytes = 1024 -> overlapping upward strips)
        CHECK(arena.release(2, copy_fn));
        CHECK(arena.find(2) == -1);
        CHECK(arena.floor == 2560);
        CHECK(arena.floor == arena.tight_floor());
        CHECK(arena.blocks[arena.find(1)].off == 3840);
        CHECK(arena.blocks[arena.find(3)].off == 3328);
        CHECK(arena.blocks[arena.find(4)].off == 2560);
        CHECK(check_pattern(mem, arena.blocks[arena.find(1)].off, 256, 1));
        CHECK(check_pattern(mem, arena.blocks[arena.find(3)].off, 512, 3));
        CHECK(check_pattern(mem, arena.blocks[arena.find(4)].off, 768, 4));
        for (size_t i = 0; i < 1536; ++i) CHECK(mem[i] == 0x5A);

        // Release remaining out of order: 3 -> 4 -> 1
        CHECK(arena.release(3, copy_fn));
        CHECK(arena.floor == 3072);
        CHECK(arena.blocks[arena.find(4)].off == 3072);
        CHECK(check_pattern(mem, arena.blocks[arena.find(1)].off, 256, 1));
        CHECK(check_pattern(mem, arena.blocks[arena.find(4)].off, 768, 4));

        CHECK(arena.release(4, copy_fn));
        CHECK(arena.floor == 3840);
        CHECK(check_pattern(mem, arena.blocks[arena.find(1)].off, 256, 1));

        CHECK(arena.release(1, copy_fn));
        CHECK(arena.floor == kTail);
        CHECK(arena.blocks.empty());
    }

    // 4. Grow middle block: both headroom D2D-style path and host-staging fallback path
    for (bool force_fallback : {false, true}) {
        const size_t kTail = force_fallback ? 1400 : 4096;
        std::vector<uint8_t> mem(kTail, 0x77);
        DynKvArenaModel arena(kTail);
        const auto copy_fn = [&](size_t d, size_t s, size_t n) {
            std::memcpy(mem.data() + d, mem.data() + s, n);
        };

        size_t o1 = 0, o2 = 0, o3 = 0;
        CHECK(arena.acquire(1, 300, o1));
        CHECK(arena.acquire(2, 200, o2));
        CHECK(arena.acquire(3, 700, o3));
        fill_pattern(mem, o1, 300, 1);
        fill_pattern(mem, o2, 200, 2);
        fill_pattern(mem, o3, 700, 3);

        const size_t new_sz = 400;
        const size_t old_floor = arena.floor;
        const int idx2 = arena.find(2);
        const size_t old_off = arena.blocks[(size_t) idx2].off;
        const size_t old_sz = arena.blocks[(size_t) idx2].bytes;

        if (!force_fallback) {
            CHECK(old_floor >= new_sz);
            const size_t tmp_off = old_floor - new_sz;
            // Copy live bytes of seq 2 into [tmp_off, tmp_off + new_sz)
            std::memcpy(mem.data() + tmp_off, mem.data() + old_off, old_sz);
            // Compact blocks below seq 2 plus the temporary grown block upward by old_sz
            const size_t span_below = old_off - tmp_off;
            dyn_kv_move_up_strips(tmp_off + old_sz, tmp_off, span_below, copy_fn);
            arena.blocks.erase(arena.blocks.begin() + idx2);
            for (size_t i = (size_t) idx2; i < arena.blocks.size(); ++i) arena.blocks[i].off += old_sz;
            arena.blocks.push_back({2, tmp_off + old_sz, new_sz});
            arena.floor = arena.tight_floor();
        } else {
            CHECK(old_floor < new_sz);
            std::vector<uint8_t> host_save(old_sz);
            std::memcpy(host_save.data(), mem.data() + old_off, old_sz);
            CHECK(arena.release(2, copy_fn));
            size_t new_off = 0;
            CHECK(arena.acquire(2, new_sz, new_off));
            std::memcpy(mem.data() + new_off, host_save.data(), old_sz);
        }

        CHECK(arena.floor == kTail - (300 + 700 + new_sz));
        CHECK(arena.floor == arena.tight_floor());
        CHECK(check_pattern(mem, arena.blocks[arena.find(1)].off, 300, 1));
        CHECK(check_pattern(mem, arena.blocks[arena.find(2)].off, old_sz, 2));
        CHECK(check_pattern(mem, arena.blocks[arena.find(3)].off, 700, 3));
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_dyn_kv_test: %d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ds4_dyn_kv_test: ok\n");
    return 0;
}
