#pragma once
// DS4_AR6_P2P: a six-member tensor-parallel group's decode all-reduce over the GPUs' direct links, ported 1:1 from
// ~/neon-ds4.1/bench_p2p_ar6.cu: Two-Shot WC (reduce-scatter + all-gather, 2 RTT) up to 24 KB on the wire, Hier 2x3
// (1S) (pair RS -> 3-way one-shot -> pair AG, 3 RTT, 1.0*B cross-root-complex) above it.  FP16 on the wire, F32
// accumulation, x in place.  Off unless DS4_AR6_P2P=1: with it off nothing here is allocated or called.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4 {

constexpr int kAr6MaxGpus = 6;
constexpr int kAr6Slots = 8;           // power of two, 4 or more: slot = seq & (kAr6Slots - 1)
constexpr int kAr6Threads = 256;       // one block a call, as the bench's
constexpr int kAr6TwoShotWire = 24576; // FP16 bytes on the wire: at most this Two-Shot WC, above Hier 2x3 (1S)

/// The six members' buffers as this rank sees them (its own at [rank]): inbox[slots][gpus][slice], mid and dst
/// [slots][slice], three flag arrays [slots][gpus].
struct Ar6Table {
    uint4* inbox[kAr6MaxGpus] = {};
    uint4* mid[kAr6MaxGpus] = {};
    uint4* dst[kAr6MaxGpus] = {};
    uint32_t* f1[kAr6MaxGpus] = {};
    uint32_t* f2[kAr6MaxGpus] = {};
    uint32_t* f3[kAr6MaxGpus] = {};
    int gpus = 0, rank = 0;
    int slice = 0;          // n_vec4 of the group's row (a writer's slice of a peer's inbox, a mid/dst row)
    int slot_mask = kAr6Slots - 1;
};

struct Ar6Group {
    int ids[kAr6MaxGpus] = {0, 0, 0, 0, 0, 0};   // the CUDA devices, member order
    int gpus = 0;
    int max_elems = 0;      // the group's row (kWin * dim): a longer n falls back to ar_rs16
    int slots = kAr6Slots;
    size_t slice = 0;       // n_vec4 of that row: a writer's slice of a peer's inbox, a mid/dst row
    Ar6Table table[kAr6MaxGpus] = {};   // the launch on member d uses table[d]
    void* owned[kAr6MaxGpus][3] = {};   // what ar6_destroy frees: inbox, mid, dst
    uint32_t* owned_flags[kAr6MaxGpus] = {};   // f1|f2|f3 of that member, one block
    bool ready = false;
    double mb = 0;          // per GPU
};

/// DS4_AR6_P2P (0: off, the engine unchanged), DS4_AR6_ALGO (0 auto by the wire size, 1 Two-Shot, 2 Hier 2x3)
bool ar6_enabled();
int ar6_algo();

/// The six devices' buffers with peer access on every pair; nullptr and err set: the caller stays host-mapped
/// (ar6_create undoes whatever it enabled before giving up).
Ar6Group* ar6_create(const std::vector<int>& ids, int max_elems, int slots, std::string& err);
void ar6_destroy(Ar6Group* g);

/// x (n floats, n % 8 == 0, n <= max_elems) -> the six members' sum in place.  seq is the group's counter, the same
/// on every member and one step a call.  false: this call cannot go over the transport (a shape it does not take, or
/// a launch that failed) - the caller uses ar_rs16_kernel then.
bool allreduce_ar6(float* x, int n, Ar6Group& g, int mi, unsigned seq, cudaStream_t s);

}  // namespace maya::ds4
