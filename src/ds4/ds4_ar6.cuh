#pragma once
// DS4_AR6_P2P: a six-member tensor-parallel group's decode all-reduce over the GPUs' direct links, ported 1:1 from
// ~/neon-ds4.1/bench_p2p_ar6.cu: Two-Shot WC (reduce-scatter + all-gather, 2 RTT) up to 24 KB on the wire, Hier 2x3
// (1S) (pair RS -> 3-way one-shot -> pair AG, 3 RTT, 1.0*B cross-root-complex) above it.  FP16 on the wire, F32
// accumulation, x in place.  Off unless DS4_AR6_P2P=1: with it off nothing here is allocated or called.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace maya::ds4 {

constexpr int kAr6MaxGpus = 6;
constexpr int kAr6MaxRanks = kAr6MaxGpus;
constexpr int kAr6Slots = 8;           // power of two, 4 or more: slot = seq & (kAr6Slots - 1)
constexpr int kAr6Threads = 256;       // one block a call, as the bench's
constexpr int kAr6ChunkBlocks = 8;     // multi-block 6-GPU Ring P2P chunk all-reduce (prefill, DS4_AR6_CHUNK_P2P=1)
constexpr int kAr6ChunkSlots = 8;      // ring pipeline slots (power of two; >= 6 guarantees 0 race across steps)
constexpr int kAr6TwoShotWire = 24576; // FP16 bytes on the wire: at most this Two-Shot WC, above Hier 2x3 (1S)
constexpr unsigned long long kAr6TimeoutMs = 10000;   // DS4_AR6_TIMEOUT_MS (0: no deadline)

/// One member's record of a wait that gave up.  Host-mapped memory, plain stores from the device (no device-side
/// atomics to host memory: x86 PCIe hosts do not support them); each rank writes only its own entry.
struct Ar6DiagEntry {
    unsigned error = 0;      // 1: this rank's wait passed its deadline
    unsigned stage = 0;      // 1 f1, 2 f2, 3 f3
    unsigned seq = 0, algo = 0, expected = 0;
    unsigned observed[kAr6MaxGpus] = {};
    unsigned long long elapsed_ns = 0, timeout_ns = 0;
};
struct Ar6Diag {
    Ar6DiagEntry rank[kAr6MaxGpus];
};

/// The six members' buffers as this rank sees them (its own at [rank]): inbox[slots][gpus][slice], mid and dst
/// [slots][slice], three flag arrays [slots][gpus].
struct Ar6Table {
    uint4* inbox[kAr6MaxGpus] = {};
    uint4* mid[kAr6MaxGpus] = {};
    uint4* dst[kAr6MaxGpus] = {};
    uint32_t* f1[kAr6MaxGpus] = {};
    uint32_t* f2[kAr6MaxGpus] = {};
    uint32_t* f3[kAr6MaxGpus] = {};
    uint4* chunk_recv[kAr6MaxGpus] = {}; // attached peer Chunk::y scratch buffers (0 extra VRAM)
    uint32_t* crdy[kAr6MaxGpus] = {};    // chunk ring ready flags: [kAr6ChunkBlocks]
    uint32_t* cstep[kAr6MaxGpus] = {};   // chunk ring step flags:  [kAr6ChunkSlots][kAr6ChunkBlocks]
    int gpus = 0, rank = 0;
    int slice = 0;          // n_vec4 of the group's row (a writer's slice of a peer's inbox, a mid/dst row)
    size_t chunk_slot_u4 = 0; // uint4s per ring slot inside chunk_recv[] (0: not attached)
    int slot_mask = kAr6Slots - 1;
    Ar6Diag* diag = nullptr;            // host-mapped: a wait that gives up records itself here
    unsigned long long timeout_ns = 0;  // 0: a wait never gives up (DS4_AR6_TIMEOUT_MS=0)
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
    uint32_t* owned_cflags[kAr6MaxGpus] = {};  // crdy|cstep of that member (chunk ring AR)
    // One strictly monotone counter a rank, spent only when this rank's call actually launches: the ring's seq can
    // then never go backwards (one counter a group would have six host threads take six different values - and the
    // six members must agree on the slot, so a per-rank counter is what keeps them in step call for call).
    std::atomic<unsigned> rank_seq[kAr6MaxRanks] = {};
    std::atomic<unsigned> chunk_call_seq[kAr6MaxRanks] = {};
    std::atomic<unsigned> chunk_step_seq[kAr6MaxRanks] = {};
    size_t chunk_slot_u4 = 0;
    std::atomic<bool> dead{false};        // a per-rank defect: no other transport may take this rank's call
    mutable std::atomic<bool> reported{false};   // (the failure line went to stderr once)
    Ar6Diag* diag = nullptr;              // cudaHostAlloc(Mapped|Portable), one entry a rank
    bool ready = false;
    double mb = 0;          // per GPU
};

/// DS4_AR6_P2P (0: off, the engine unchanged), DS4_AR6_ALGO (0 auto by the wire size, 1 Two-Shot, 2 Hier 2x3)
bool ar6_enabled();
bool ar6_chunk_enabled();
bool ar6_4to6_enabled();
int ar6_algo();

/// The six devices' buffers with peer access on every pair; nullptr and err set: the caller stays host-mapped
/// (ar6_create undoes whatever it enabled before giving up).
Ar6Group* ar6_create(const std::vector<int>& ids, int max_elems, int slots, std::string& err);
void ar6_destroy(Ar6Group* g);

/// What one call did: kLaunched (the kernel is on the stream), kNotAr6 (the shape this transport does not take - the
/// same answer on every member, so the caller may use its other transport), kFailed (this rank's call could not go
/// over this transport: sticky, and mixing transports inside a group would hang - the caller must stop).
enum class Ar6Call { kLaunched, kNotAr6, kFailed };

/// x (n floats, n % 8 == 0, n <= max_elems) -> the six members' sum in place.  The sequence is this rank's own
/// counter (g.rank_seq[mi]), spent after the deterministic checks below and so identical on every member call for
/// call.  A wait that passes its deadline records itself in g.diag and the kernel returns (no endless spin).
Ar6Call allreduce_ar6(float* x, int n, Ar6Group& g, int mi, cudaStream_t s);
/// Specialized 4->6 decode all-reduce when ranks 0 and 1 have zero input (attention with 4 head-bearing GPUs 2..5):
/// skips rank 0/1 sends and exploits PHB pairs (2,3) and (4,5).  Shares rank_seq and buffers with allreduce_ar6.
Ar6Call allreduce_ar6_4to6(float* x, int n, Ar6Group& g, int mi, cudaStream_t s);
/// Attach peer Chunk::y scratch buffers (one per GPU, >= bytes each) for 0-VRAM-overhead 6-GPU Ring chunk all-reduce.
void ar6_attach_chunk_bufs(Ar6Group& g, const std::vector<void*>& bufs, size_t bytes);
/// Multi-block 6-GPU Ring P2P all-reduce for large prefill chunks (n % 8 == 0, n >= 64, 0 extra VRAM via Chunk::y).
Ar6Call allreduce_ar6_chunk(float* x, int n, Ar6Group& g, int mi, cudaStream_t s);
/// Sticky: a rank failed to launch, or a wait timed out - the group's sums are invalid, the model must be reloaded.
bool ar6_failed(const Ar6Group& g);
/// One AR6_TIMEOUT line per failing rank (empty: nothing failed), read from the host-mapped diagnostics.
std::string ar6_failure_text(const Ar6Group& g);

}  // namespace maya::ds4
