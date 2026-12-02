// tests/ds4_cpu_split_test.cpp - DS4_CPU_SPLIT_COLS / DS4_CPU_SPLIT_DOWN (src/ds4/ds4_cpu_exl3.hpp): the CPU lane's
// EXL3 experts with a small call's pieces cut into column runs, against the uncut schedule bit for bit (no GPU, no model).
//
//   ds4_cpu_split_test [--small] [--threads N,N,...]
//
// DeepSeek-V4.1-Flash's geometry (5120 -> 2304 -> 5120; --small 1280 -> 768 -> 1280 for a slow CPU), random trellis
// words for K 2 (k2 4) and K 2.5 (k2 5), one and two NUMA parts (a pool a part, node 0's caller helping as the engine's
// service thread does), 1, 2, 3 and 6 entries of one token each (decode), of 1-3 tokens and of 4-8 tokens (verify
// windows; the wider one's first entry 8 tokens, the kernels' widest call, the others 4 + i % 5, so a cut call of one or
// two entries reaches the kernels' N >= 4 and N = 8 code too), several thread counts (1, 2, 5, 16, 30 by default).
// Each case's outputs from the four steps uncut (the reference: today's schedule) against the uncut flow, the split
// steps and the split flow (both pieces), and the split-down steps and flow (the down's alone, DS4_CPU_SPLIT_DOWN,
// the gate / up whole: R0 = 1), memcmp; the scratch is poisoned with NaN before every run, so a run that left a sum
// unwritten cannot pass on the reference's leftovers.  Also: the runs exl3_split_runs picks (the 3090 box's lane: 29
// workers + the service thread, one part), the batches' job counts with the split, and that the cases cut both steps
// somewhere (else the test proves nothing).
//
// Then DS4_CPU_SPLIT_DOWN's own matrix (test_down_matrix): R0 = 1 and R2 forced to 1, 2, 4, 5 and 8 (the divisors of
// the down's bands), 1-6 entries of 1, 2, 4 and 8 tokens, 1 and 2 parts, 1 / 8 / 48 threads, steps and flow, each
// against the uncut steps bit for bit, with the batches' job counts (step 0's ne 2 GQ jobs, not R0 times them: the
// gate / up whole) and the engine's own path (split_down_w, R2 picked by exl3_split_runs) held to the same outputs.
//
// The EXL3 kernels run on the one tier this CPU picks (exl3_cpu_tier(), printed at start-up): 0 scalar, 1 AVX2 + FMA +
// F16C, 2 AVX-512 F/BW, 3 AVX-512 VNNI - the widest the CPU has.  MAYA_FORCE_AVX2=1 keeps an AVX-512 CPU on tier 1
// (ctest ds4_cpu_split_test_avx2; on a CPU without AVX-512 that is the default run again).  Tier 2 cannot be forced on a
// VNNI CPU (it always takes 3), so only a CPU with AVX-512 F/BW and no VNNI tests it.
#include "../src/ds4/ds4_cpu_exl3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace kc = maya::kernels::cpu;
using maya::ds4::Exl3Lane;
using maya::ds4::LaneEnt;
using maya::ds4::Pool;

static constexpr int kWin = 16, kSlots = 64, kExp = 6;   // token rows of x, the slots, distinct experts

static int g_fail = 0;

static void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

// the runs exl3_split_runs picks: (jobs, threads, bands) -> runs
static void test_runs() {
    struct C {
        int jobs, threads, bands, want;
    };
    // the box: 30 threads a call, one part - gate / up 2 GQ = 40 jobs an entry over 18 bands, down DQ = 18 jobs an
    // entry over 40 bands (5120 -> 2304 -> 5120)
    const C cs[] = {
        {40, 30, 18, 3},     // one entry's gate / up: 2 rounds -> 4 of a third (ideal 1.33)
        {80, 30, 18, 3},     // two entries: 3 rounds -> 8 of a third (ideal 2.67)
        {120, 30, 18, 1},    // three: 4 rounds already whole
        {240, 30, 18, 1},    // six: 8 jobs a thread, the cap
        {18, 30, 40, 5},     // one entry's down: 1 round, 12 threads idle -> 3 of a fifth (ideal 0.6)
        {36, 30, 40, 5},     // two: 2 rounds -> 6 of a fifth (ideal 1.2)
        {54, 30, 40, 1},     // three: 2 rounds, no cut does better
        {108, 30, 40, 1},    // six
        {18, 1, 40, 1},      // one thread: nothing to gain
        {18, 0, 40, 1},      // off
        {0, 30, 40, 1},      // no jobs
        {40, 30, 1, 1},      // one band: nothing to cut
        {20, 30, 7, 7},      // a prime band count: 7 runs or none (equal runs only)
        {20, 30, 9, 3},      // two parts' gate / up (9 bands): 1 round of 20 -> 2 of a third (ideal 0.67)
        // DS4_CPU_SPLIT_DOWN: the down's runs for the same calls at 1 / 8 / 48 threads (R0 stays 1)
        {18, 8, 40, 2},      // one entry's down at 8 threads: 3 rounds -> 5 of a half (ideal 0.6)
        {36, 8, 40, 1},      // two: 5 rounds, no cut under the 8-jobs-a-thread cap
        {108, 8, 40, 1},     // six: 14 jobs a thread, the cap
        {18, 48, 40, 8},     // 48 threads: 1 round of 18 -> 3 of an eighth (ideal 0.375)
        {36, 48, 40, 4},     // two: 1 round -> 3 of a quarter (ideal 0.5)
        {108, 48, 40, 2},    // six: 3 rounds -> 5 of a half (ideal 0.67)
    };
    for (const C& c : cs) {
        const int got = maya::ds4::exl3_split_runs(c.jobs, c.threads, c.bands);
        expect(got == c.want, "exl3_split_runs(" + std::to_string(c.jobs) + ", " + std::to_string(c.threads) + ", " +
                                  std::to_string(c.bands) + ") = " + std::to_string(got) + ", want " +
                                  std::to_string(c.want));
    }
    // whatever the inputs: a divisor of the bands, at most kSplitJobs jobs a thread once cut
    for (int w = 1; w <= 64; ++w)
        for (int j = 1; j <= 300; ++j)
            for (int b : {1, 2, 7, 9, 18, 20, 40}) {
                const int s = maya::ds4::exl3_split_runs(j, w, b);
                if (s < 1 || b % s != 0 || (s > 1 && (long) j * s > (long) maya::ds4::kSplitJobs * w)) {
                    expect(false, "exl3_split_runs(" + std::to_string(j) + ", " + std::to_string(w) + ", " +
                                      std::to_string(b) + ") = " + std::to_string(s) + ": not a divisor or too many");
                    return;
                }
            }
}

// one geometry's synthetic weights (an expert's gate, up and down trellis words and their scales), the lane's scratch
// and the lane itself: a part() handing out node X's piece of an expert's matrix, as the engine's does
struct Fx {
    int E, FF, NH, FFh, Eh, GQ, DQ, GB, DB;
    int k2;
    std::vector<uint32_t> tr;
    std::vector<uint16_t> suh_gu, svh_gu, suh_d, svh_d;
    std::vector<float> xh, xsb, acc, xhd, xsd, accd, yd;
    Exl3Lane c;

    Fx(int E_, int FF_, int NH_, int k2_, std::mt19937& rs)
        : E(E_), FF(FF_), NH(NH_), FFh(FF_ / NH_), Eh(E_ / NH_), GQ(E_ / 256), DQ(FF_ / 128), GB(FFh / 128),
          DB(Eh / 128), k2(k2_) {
        // [expert][part]: gate | up | down trellis words; the scales as the engine's (suh whole, svh a part's)
        const size_t w_gu = (size_t) (E / 16) * (FFh / 16) * 4 * k2, w_d = (size_t) (FF / 16) * (Eh / 16) * 4 * k2;
        const size_t w_part = 2 * w_gu + w_d;
        tr.assign((size_t) kExp * NH * w_part, 0);
        for (auto& w : tr) w = (uint32_t) rs();
        suh_gu.assign((size_t) kExp * 2 * E, 0);
        svh_gu.assign((size_t) kExp * NH * 2 * FFh, 0);
        suh_d.assign((size_t) kExp * FF, 0);
        svh_d.assign((size_t) kExp * NH * Eh, 0);
        auto scale = [&] { return (uint16_t) (0x3800 + (rs() % 0x0800)); };   // FP16 0.5 .. 1.0
        for (auto* v : {&suh_gu, &svh_gu, &suh_d, &svh_d})
            for (auto& s : *v) s = scale();
        xh.assign((size_t) NH * kSlots * 2 * E, 0.0f);
        xsb.assign((size_t) NH * kSlots * 2 * (E / 128), 0.0f);
        acc.assign((size_t) NH * kSlots * 2 * GQ * FFh, 0.0f);
        xhd.assign((size_t) kSlots * FF, 0.0f);
        xsd.assign((size_t) kSlots * (FF / 128), 0.0f);
        accd.assign((size_t) NH * kSlots * DQ * Eh, 0.0f);
        yd.assign((size_t) kSlots * E, 0.0f);
        c.E = E;
        c.FF = FF;
        c.NH = NH;
        c.slots = kSlots;
        c.lim = 10.0f;
        c.xh = xh.data();
        c.xsb = xsb.data();
        c.acc = acc.data();
        c.xhd = xhd.data();
        c.xsd = xsd.data();
        c.accd = accd.data();
        c.yd = yd.data();
        c.alloc_counters(NH);
    }
    kc::Exl3Part part(int e, int X, int r) const {
        kc::Exl3Part p;
        const size_t w_gu = (size_t) (E / 16) * (FFh / 16) * 4 * k2, w_d = (size_t) (FF / 16) * (Eh / 16) * 4 * k2;
        const uint32_t* b = tr.data() + ((size_t) e * NH + X) * (2 * w_gu + w_d);
        p.k2 = k2;
        if (r < 2) {
            p.trellis = b + (size_t) r * w_gu;
            p.suh = suh_gu.data() + ((size_t) e * 2 + r) * E;
            p.svh = svh_gu.data() + (((size_t) e * NH + X) * 2 + r) * FFh;
            p.k = E;
            p.n = FFh;
        } else {
            p.trellis = b + 2 * w_gu;
            p.suh = suh_d.data() + (size_t) e * FF;
            p.svh = svh_d.data() + ((size_t) e * NH + X) * Eh;
            p.k = FF;
            p.n = Eh;
        }
        return p;
    }
    void poison() {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (auto* v : {&xh, &xsb, &acc, &xhd, &xsd, &accd, &yd}) std::fill(v->begin(), v->end(), nan);
    }
    std::vector<float> out(int rows) const { return std::vector<float>(yd.begin(), yd.begin() + (size_t) rows * E); }
};

// the engine's pools for W threads and a nodes() collecting the batches asked for
struct Pools {
    int NH, W;
    std::vector<std::unique_ptr<Pool>> p;
    std::vector<std::pair<int, int>> batches;   // (jobs, step) of each nodes() call
    Pools(int NH_, int W_) : NH(NH_), W(W_) {
        for (int X = 0; X < NH; ++X) p.push_back(std::make_unique<Pool>(X == 0 ? W - 1 : W, std::vector<int>{}, 50));
    }
    // node 0's W - 1 workers and the caller, the other nodes' W workers each
    void nodes(int n, const std::function<void(int)>* f, int ph) {
        batches.push_back({n, ph});
        for (int X = 0; X < NH; ++X) p[(size_t) X]->start(n, f[X]);
        p[0]->help();
        for (int X = 0; X < NH; ++X) p[(size_t) X]->wait();
    }
};

static void nophase(int) {}

// DS4_CPU_SPLIT_DOWN's matrix: R0 = 1 (gate / up whole), R2 forced to the divisors of the down's bands, against the
// uncut steps bit for bit - steps and flow, 1-6 entries of 1, 2, 4 and 8 tokens, 1 / 8 / 48 threads (the caller's
// thread count of the box's lane is 48).  Every cell also runs the engine's own path (c.split_down_w) and holds it to
// the same outputs and the batches of the R2 exl3_split_runs picks.
static void test_down_matrix(const std::vector<float>& x, int E, int FF, int NH, int k2, const std::vector<int>& threads,
                             long& cells, long& differ, long& cut) {
    std::mt19937 mrs(11);   // (its own sequence: the matrix is the same on every CPU)
    Fx fx(E, FF, NH, k2, mrs);
    const long cells0 = cells, differ0 = differ;
    auto part = [&fx](int e, int X, int r) { return fx.part(e, X, r); };
    const int GQ = fx.GQ, DQ = fx.DQ, GB = fx.GB, DB = fx.DB;
    for (const int W : threads) {
        Pools pl(NH, W);
        auto nodes = [&pl](int n, const std::function<void(int)>* f, int ph) { pl.nodes(n, f, ph); };
        for (const int ne : {1, 2, 3, 4, 5, 6})
            for (const int T : {1, 2, 4, 8}) {
                std::vector<LaneEnt> ents;
                int rows = 0;
                for (int i = 0; i < ne; ++i) {
                    LaneEnt en;
                    en.e = (i + ne + T) % kExp;
                    en.n = T;
                    for (int t = 0; t < T; ++t) en.tok[t] = (i * 5 + t * 3 + T) % kWin;
                    en.slot0 = rows;
                    rows += T;
                    ents.push_back(en);
                }
                expect(rows <= kSlots, "the entries' rows exceed the slots");
                const std::string what = "down matrix K2 " + std::to_string(k2) + ", " + std::to_string(NH) + " part(s), " +
                                         std::to_string(W) + " threads, " + std::to_string(ne) + " entries of " +
                                         std::to_string(T) + " tokens";
                // uncut steps: the reference (today's schedule, R0 = R2 = 1)
                fx.poison();
                pl.batches.clear();
                fx.c.split_w = 0;
                fx.c.split_down_w = 0;
                maya::ds4::exl3_experts(fx.c, x.data(), (size_t) E, ents.data(), ne, part, nodes, nophase, false);
                const std::vector<float> ref = fx.out(rows);
                {
                    const std::vector<std::pair<int, int>> want = {
                        {ne * 2 * GQ, 0}, {ne * GB, 1}, {ne * DQ, 2}, {ne * DB, 3}};
                    expect(pl.batches == want, what + ", uncut: the batches' job counts");
                }
                // the engine's own path: c.split_down_w = W, R2 picked by exl3_split_runs, R0 = 1
                const int auto_r2 = W > 1 ? maya::ds4::exl3_split_runs(ne * DQ, W, DB) : 1;
                for (const bool flow : {false, true}) {
                    fx.poison();
                    pl.batches.clear();
                    fx.c.split_w = 0;
                    fx.c.split_down_w = W;
                    maya::ds4::exl3_experts(fx.c, x.data(), (size_t) E, ents.data(), ne, part, nodes, nophase, flow);
                    fx.c.split_down_w = 0;
                    const std::vector<float> got = fx.out(rows);
                    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                        ++differ;
                        size_t i = 0;
                        while (i < ref.size() && std::memcmp(&ref[i], &got[i], sizeof(float)) == 0) ++i;
                        expect(false, what + ", split down (engine, runs 1 / " + std::to_string(auto_r2) + (flow ? ", flow" : ", steps") +
                                          "): row " + std::to_string(i / (size_t) E) + " col " + std::to_string(i % (size_t) E) +
                                          " steps " + std::to_string(ref[i]) + " got " + std::to_string(got[i]));
                    }
                    const std::vector<std::pair<int, int>> want = flow
                        ? std::vector<std::pair<int, int>>{{ne * 2 * GQ + ne * GB + ne * DQ * auto_r2 + ne * DB, -1}}
                        : std::vector<std::pair<int, int>>{{ne * 2 * GQ, 0}, {ne * GB, 1}, {ne * DQ * auto_r2, 2}, {ne * DB, 3}};
                    expect(pl.batches == want, what + ", split down (engine): the batches' job counts (runs 1 / " +
                                                  std::to_string(auto_r2) + ")");
                }
                // R2 forced: 1, 2, 4, 5, 8 (a run holds whole bands: only the divisors of the down's bands)
                for (const int R2 : {1, 2, 4, 5, 8}) {
                    if (DB % R2 != 0) continue;
                    ++cut;
                    for (const bool flow : {false, true}) {
                        fx.poison();
                        pl.batches.clear();
                        maya::ds4::exl3_experts_cols(fx.c, x.data(), (size_t) E, ents.data(), ne, part, nodes, nophase,
                                                    flow, 1, R2);
                        const std::vector<float> got = fx.out(rows);
                        ++cells;
                        if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                            ++differ;
                            size_t i = 0;
                            while (i < ref.size() && std::memcmp(&ref[i], &got[i], sizeof(float)) == 0) ++i;
                            expect(false, what + ", R0 1 / R2 " + std::to_string(R2) + (flow ? ", flow" : ", steps") +
                                              ": row " + std::to_string(i / (size_t) E) + " col " + std::to_string(i % (size_t) E) +
                                              " steps " + std::to_string(ref[i]) + " got " + std::to_string(got[i]));
                        }
                        const std::vector<std::pair<int, int>> want = flow
                            ? std::vector<std::pair<int, int>>{{ne * 2 * GQ + ne * GB + ne * DQ * R2 + ne * DB, -1}}
                            : std::vector<std::pair<int, int>>{{ne * 2 * GQ, 0}, {ne * GB, 1}, {ne * DQ * R2, 2}, {ne * DB, 3}};
                        expect(pl.batches == want, what + ", R0 1 / R2 " + std::to_string(R2) +
                                                      ": the batches' job counts (step 0 R0 = 1)");
                    }
                }
            }
    }
    std::printf("down matrix K2 %d, %d part(s): %ld cells, %ld runs differ\n", k2, NH, cells - cells0, differ - differ0);
}

int main(int argc, char** argv) {
    bool small = false;
    std::vector<int> thread_counts = {1, 2, 5, 16, 30};
    std::vector<int> down_threads = {1, 8, 48};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--small") small = true;
        else if (a == "--threads" && i + 1 < argc) {
            thread_counts.clear();
            std::string v = argv[++i];
            for (size_t p = 0; p < v.size();) {
                size_t q = v.find(',', p);
                if (q == std::string::npos) q = v.size();
                thread_counts.push_back(std::max(1, std::atoi(v.substr(p, q - p).c_str())));
                p = q + 1;
            }
            down_threads = thread_counts;
        }
    }
    // the kernels' tier this run tests (src/kernels/cpu/exl3_cpu.cpp detect_tier)
    const int tier = kc::exl3_cpu_tier();
    const char* tier_names[] = {"scalar", "AVX2 + FMA + F16C", "AVX-512 F/BW", "AVX-512 VNNI"};
    const char* force = std::getenv("MAYA_FORCE_AVX2");
    const bool forced = force != nullptr && force[0] == '1';
    std::printf("EXL3 CPU tier %d (%s)%s\n", tier, tier >= 0 && tier <= 3 ? tier_names[tier] : "unknown",
                forced ? ", MAYA_FORCE_AVX2=1" : "");
    expect(tier >= 0 && tier <= 3, "exl3_cpu_tier() = " + std::to_string(tier) + ", not 0-3");
    expect(!forced || tier <= 1, "MAYA_FORCE_AVX2=1 but tier " + std::to_string(tier));
    test_runs();

    const int E = small ? 1280 : 5120, FF = small ? 768 : 2304;
    std::mt19937 rs(11);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) kWin * E);
    for (auto& v : x) v = nd(rs);

    long cases = 0, cut_gu = 0, cut_dn = 0, differ = 0;
    for (const int k2 : {4, 5}) {
        for (const int NH : {1, 2}) {
            Fx fx(E, FF, NH, k2, rs);
            auto part = [&fx](int e, int X, int r) { return fx.part(e, X, r); };
            const int GQ = fx.GQ, DQ = fx.DQ, GB = fx.GB, DB = fx.DB;
            for (const int W : thread_counts) {
                Pools pl(NH, W);
                auto nodes = [&pl](int n, const std::function<void(int)>* f, int ph) { pl.nodes(n, f, ph); };
                for (const int ne : {1, 2, 3, 6})
                    for (const int window : {0, 1, 2}) {   // tokens an entry: 1; 1-3; 4-8 (the first entry 8)
                        std::vector<LaneEnt> ents;
                        int rows = 0;
                        for (int i = 0; i < ne; ++i) {
                            LaneEnt en;
                            en.e = (i + ne + window) % kExp;
                            en.n = window == 2 ? (i == 0 ? kc::kExl3CpuMaxN : 4 + i % 5) : window ? 1 + i % 3 : 1;
                            for (int t = 0; t < en.n; ++t) en.tok[t] = (i * 5 + t * 3 + window) % kWin;
                            en.slot0 = rows;
                            rows += en.n;
                            ents.push_back(en);
                        }
                        expect(rows <= kSlots, "the entries' rows exceed the slots");
                        const std::string what = "K2 " + std::to_string(k2) + ", " + std::to_string(NH) + " part(s), " +
                                                 std::to_string(W) + " threads, " + std::to_string(ne) + " entries" +
                                                 (window == 2 ? " (4-8 tokens)" : window ? " (1-3 tokens)" : "");
                        auto run = [&](int split_w, int split_down_w, bool flow) {
                            fx.poison();
                            pl.batches.clear();
                            fx.c.split_w = split_w;
                            fx.c.split_down_w = split_down_w;
                            maya::ds4::exl3_experts(fx.c, x.data(), (size_t) E, ents.data(), ne, part, nodes, nophase,
                                                    flow);
                            fx.c.split_w = 0;
                            fx.c.split_down_w = 0;
                            return fx.out(rows);
                        };
                        const std::vector<float> ref = run(0, 0, false);
                        bool finite = true;
                        for (float v : ref) finite = finite && std::isfinite(v);
                        expect(finite, what + ": the reference has non-finite outputs (the synthetic weights' scale)");
                        const int R0 = W > 1 ? maya::ds4::exl3_split_runs(ne * 2 * GQ, W, GB) : 1;
                        const int R2 = W > 1 ? maya::ds4::exl3_split_runs(ne * DQ, W, DB) : 1;
                        cut_gu += R0 > 1;
                        cut_dn += R2 > 1;
                        struct V {
                            const char* name;
                            int split_w, split_down_w;
                            bool flow;
                        };
                        const V vs[] = {
                            {"uncut flow", 0, 0, true},
                            // (DS4_CPU_SPLIT_COLS sets both fields: both pieces cut, as it always did)
                            {"split cols steps", W, W, false},
                            {"split cols flow", W, W, true},
                            {"split down steps", 0, W, false},
                            {"split down flow", 0, W, true},
                        };
                        for (const V& v : vs) {
                            const std::vector<float> got = run(v.split_w, v.split_down_w, v.flow);
                            if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) != 0) {
                                ++differ;
                                size_t i = 0;
                                while (i < ref.size() && std::memcmp(&ref[i], &got[i], sizeof(float)) == 0) ++i;
                                expect(false, what + ", " + v.name + ": row " + std::to_string(i / (size_t) E) +
                                                  " col " + std::to_string(i % (size_t) E) + " steps " +
                                                  std::to_string(ref[i]) + " got " + std::to_string(got[i]));
                            }
                            // the batches the split asked the pools for
                            const int r0 = v.split_w > 1 ? R0 : 1, r2 = v.split_down_w > 1 ? R2 : 1;
                            if (v.split_w > 0 || v.split_down_w > 0) {
                                const std::vector<std::pair<int, int>> want = v.flow
                                    ? std::vector<std::pair<int, int>>{{ne * 2 * GQ * r0 + ne * GB + ne * DQ * r2 + ne * DB, -1}}
                                    : std::vector<std::pair<int, int>>{{ne * 2 * GQ * r0, 0}, {ne * GB, 1},
                                                                       {ne * DQ * r2, 2}, {ne * DB, 3}};
                                expect(pl.batches == want, what + ", " + v.name + ": the batches' job counts (runs " +
                                                              std::to_string(r0) + " / " + std::to_string(r2) + ")");
                            }
                        }
                        ++cases;
                    }
            }
            std::printf("K2 %d, %d part(s): done\n", k2, NH);
        }
    }
    // a negative control of the matrix itself: some case must have cut each step, else nothing above tested the cut
    expect(cut_gu > 0, "no case cut the gate / up pieces");
    expect(cut_dn > 0, "no case cut the down pieces");
    std::printf("split, tier %d: %ld cases (gate / up cut in %ld, down in %ld), %ld runs differ from the uncut steps, "
                "bit for bit\n",
                tier, cases, cut_gu, cut_dn, differ);

    // DS4_CPU_SPLIT_DOWN: R0 = 1, R2 forced to 1, 2, 4, 5 and 8, and the engine's own path
    long cells = 0, mcut = 0, mdiffer = 0;
    for (const int k2 : {4, 5})
        for (const int NH : {1, 2}) test_down_matrix(x, E, FF, NH, k2, down_threads, cells, mdiffer, mcut);
    expect(mcut > 0, "the down matrix cut no case (no R2 > 1)");
    std::printf("down (R0 1, R2 1 / 2 / 4 / 5 / 8): %ld cells, %ld runs differ from the uncut steps, bit for bit\n",
                cells, mdiffer);

    std::printf("%s\n", g_fail == 0 ? "ds4_cpu_split_test: ok" : "ds4_cpu_split_test: FAIL");
    return g_fail == 0 ? 0 : 1;
}
