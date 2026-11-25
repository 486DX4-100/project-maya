// src/ds4/ds4_knobs.hpp - ds4 speed knobs that can change while the engine runs (no restart).
// Each starts from its env setting; a request's strata_tune key (serve forwards it as a GEN key) or a line of the
// knob file (MAYA_DS4_KNOB_FILE, key=value lines, re-read between requests when its mtime changes) sets it.
// STICKY, process-wide: a value stays until set again; running requests see it from their next piece / launch.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <fstream>
#include <mutex>
#include <sys/stat.h>
#include "strata/platform/idle_gate.hpp"

namespace strata::ds4 {

struct Knobs {
    std::atomic<int> fat_moe{0};            // fat_moe        0/1   (MAYA_DS4_FAT_MOE)
    std::atomic<int> fat_threshold{32};     // fat_threshold  rows  (MAYA_DS4_FAT_THRESHOLD)
    std::atomic<int> mixed_cap{0};          // mixed_prefill_cap tokens, 0 off (MAYA_DS4_MIXED_PREFILL_CAP)
    std::atomic<int> read_share{0};         // read_share     percent 0..90 (MAYA_DS4_READ_SHARE)
    std::atomic<int> read_piece{1};         // read_piece     chunks a pipeline stage (MAYA_DS4_READ_PIECE)
    std::atomic<int> read_rounds{1};        // read_rounds    (MAYA_DS4_READ_ROUNDS)
    std::atomic<int> index_tc{-1};          // index_tc       -1 default, 0/1 (DS4_INDEX_TC)
    std::atomic<int> eg_late{0};            // eg_late        0/1   (DS4_EG_LATE)
    std::atomic<int> hc_mix_rows{0};        // hc_mix_rows    0/1   (DS4_HC_MIX_ROWS)
    std::atomic<int> crew_spin_us{0};       // crew_spin_us   0..100000 us, spin before a device worker thread sleeps (default 0)
    std::atomic<int> service_nap_us{-1};    // service_nap_us   CPU expert service thread's idle nap, us; -1 = env/default (MAYA_DS4_SERVICE_NAP_US)
    std::atomic<int> service_sleep_ms{-1};  // service_sleep_ms its deep idle sleep, ms; -1 = env/default (MAYA_DS4_SERVICE_SLEEP_MS)
    std::atomic<int> hc_mix_split{-1};      // hc_mix_split   0/1/2, -1 = the load-time DS4_HC_MIX_SPLIT
    std::atomic<int> yoco_cone{0};          // yoco_cone      0/1   (DS4_YOCO_CONE; a prompt's plan)
    // the expert cache's copy waits (cache swap threads, recent-slot fill thread: a held copy waits for its group's turn,
    // copy_open): 50 us polls for idle_backoff_ms (0 = always, the old behaviour), then idle_nap_us, and after 10x
    // idle_backoff_ms idle_sleep_ms - a window's end wakes them at once
    std::atomic<int> idle_backoff_ms{20};   // idle_backoff_ms 0..60000 (MAYA_DS4_IDLE_BACKOFF_MS)
    std::atomic<int> idle_nap_us{1000};     // idle_nap_us    50..100000 (MAYA_DS4_IDLE_NAP_US)
    std::atomic<int> idle_sleep_ms{20};     // idle_sleep_ms  1..1000 (MAYA_DS4_IDLE_SLEEP_MS)
    std::atomic<long long> file_mtime{-1};
};

inline const char* knob_env(const char* name) {   // MAYA_<name>, STRATA_<name>, <name>
    for (const char* pre : {"MAYA_", "STRATA_", ""}) {
        const std::string k = std::string(pre) + name;
        if (const char* v = std::getenv(k.c_str())) return v;
    }
    return nullptr;
}

inline Knobs& knobs() {
    static Knobs s;
    static const bool init = [] {
        auto geti = [](const char* n, int d) { const char* v = knob_env(n); return v ? std::atoi(v) : d; };
        s.fat_moe = geti("DS4_FAT_MOE", 0) != 0;
        s.fat_threshold = std::max(1, geti("DS4_FAT_THRESHOLD", 32));
        s.mixed_cap = std::max(0, geti("DS4_MIXED_PREFILL_CAP", 0));
        s.read_share = std::max(0, std::min(90, geti("DS4_READ_SHARE", 0)));
        s.read_piece = std::max(1, geti("DS4_READ_PIECE", 1));
        s.read_rounds = std::max(1, geti("DS4_READ_ROUNDS", 1));
        s.eg_late = geti("DS4_EG_LATE", 0) != 0;
        s.hc_mix_rows = geti("DS4_HC_MIX_ROWS", 0) != 0;
        s.crew_spin_us = std::max(0, std::min(100000, geti("DS4_CREW_SPIN_US", 0)));
        s.yoco_cone = geti("DS4_YOCO_CONE", 0) != 0;
        s.idle_backoff_ms = std::max(0, std::min(60000, geti("DS4_IDLE_BACKOFF_MS", 20)));
        s.idle_nap_us = std::max(50, std::min(100000, geti("DS4_IDLE_NAP_US", 1000)));
        s.idle_sleep_ms = std::max(1, std::min(1000, geti("DS4_IDLE_SLEEP_MS", 20)));
        const char* tc = knob_env("DS4_INDEX_TC");
        s.index_tc = tc == nullptr ? -1 : std::atoi(tc) != 0;
        return true;
    }();
    (void) init;
    return s;
}

// the threshold the fat MoE path runs at now (0: off)
inline int fat_moe_rows_now() { Knobs& k = knobs(); return k.fat_moe.load(std::memory_order_relaxed) ? k.fat_threshold.load(std::memory_order_relaxed) : 0; }

// set one knob by its strata_tune / file name; false: not a knob
inline bool knob_set(const std::string& key, const std::string& val) {
    Knobs& k = knobs();
    const int x = std::atoi(val.c_str());
    int applied = x;
    if (key == "fat_moe") k.fat_moe = applied = x != 0;
    else if (key == "fat_threshold") k.fat_threshold = applied = std::max(1, x);
    else if (key == "mixed_prefill_cap") k.mixed_cap = applied = std::max(0, x);
    else if (key == "read_share") k.read_share = applied = std::max(0, std::min(90, x));
    else if (key == "read_piece") k.read_piece = applied = std::max(1, x);
    else if (key == "read_rounds") k.read_rounds = applied = std::max(1, x);
    else if (key == "eg_late") k.eg_late = applied = x != 0;
    else if (key == "hc_mix_rows") k.hc_mix_rows = applied = x != 0;
    else if (key == "crew_spin_us") k.crew_spin_us = applied = std::max(0, std::min(100000, x));
    else if (key == "service_nap_us") k.service_nap_us = applied = x < 0 ? -1 : std::max(strata::platform::kIdleNapUsMin, std::min(strata::platform::kIdleNapUsMax, x));
    else if (key == "service_sleep_ms") k.service_sleep_ms = applied = x < 0 ? -1 : std::max(strata::platform::kIdleSleepMsMin, std::min(strata::platform::kIdleSleepMsMax, x));
    else if (key == "idle_backoff_ms") k.idle_backoff_ms = applied = std::max(0, std::min(60000, x));
    else if (key == "idle_nap_us") k.idle_nap_us = applied = std::max(50, std::min(100000, x));
    else if (key == "idle_sleep_ms") k.idle_sleep_ms = applied = std::max(1, std::min(1000, x));
    else if (key == "hc_mix_split") k.hc_mix_split = applied = x < 0 ? -1 : std::min(2, x);
    else if (key == "yoco_cone") k.yoco_cone = applied = x != 0;
    else if (key == "index_tc") k.index_tc = applied = x < 0 ? -1 : x != 0;
    else return false;
    std::fprintf(stderr, "ds4 knob: %s = %d\n", key.c_str(), applied);
    return true;
}

// MAYA_DS4_KNOB_FILE: key=value lines ('#' comments); re-read when the mtime changed.  Cheap: one stat.
inline void knob_file_poll() {
    static const char* path = std::getenv("MAYA_DS4_KNOB_FILE");
    if (path == nullptr || !*path) return;
    struct stat st;
    if (::stat(path, &st) != 0) return;
    const long long mt = (long long) st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec;
    if (knobs().file_mtime.exchange(mt) == mt) return;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        const size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
            return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
        };
        knob_set(trim(line.substr(0, eq)), trim(line.substr(eq + 1)));
    }
}

}  // namespace strata::ds4
