// include/strata/kernels/kv_stream.hpp - KV streaming for the QSA layers (docs/kv-streaming-design.md).
//
// A streamed QSA layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory, laid out exactly as a
// fully resident pool with the identity page table would be. VRAM holds a pool of `n_slots` pages (one page =
// `page_size` = 4 cells = one indexer block, all KV heads, K and V: 4,224 B in int8), and the page table becomes a
// RESIDENCY MAP: `page_table[block]` is the slot holding that block, or -1.
//
// Every reader (`qsa_decode_attn_*`, `kv_gather_*`) is unchanged: it goes through the page table as before. What
// changes is that after the selection and before the attention, `kv_stream_resolve` makes every block the
// selection names resident - on device, inside the captured graphs:
//   1. one block of 1,024 threads walks the selected ids: a resident block gets this call's epoch and its clock
//      reference bit, a missing block is claimed once (page_table -1 -> -2) into a miss list;
//   2. the same block picks one victim slot per miss with a CLOCK sweep (second chance) that never takes a slot
//      this call uses, re-points the page table (old block -> -1, new block -> slot);
//   3. a copy kernel reads the missed blocks from the host copy (zero-copy, over PCIe) into their slots.
// Writers (`kv_append_*`) write the host copy always, and the slot only if the block is resident, so the slots
// never go stale and nothing needs invalidating - not after a rejected draft, not on a conversation-cache resume.
//
// A RING (the MTP drafter, which only ever reads its last `window` cells) uses the same host copy with a static
// table `block -> block % n_slots` and no resolve: the ring is refilled from the host copy on a resume.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace strata::kernels {

/// The host copy of one layer's K/V: device-mapped pointers (UVA) into pinned memory, identity layout
/// `[block][kv_head][page_size][head_dim]`. All null when the layer is fully resident.
struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< q4_0 mode (kv_q4.hpp): block_q4_0 codes, 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr; }
};

/// The KV storage format, for the functions below that move whole blocks (`fmt`): fp16, int8 (+ scales), q4_0, and
/// K8V4 (`--kv k8v4`: K as int8 codes + scales, V as rotated q4_0 - three runs, `k_q`, `k_scale`, `v_q4`).
/// (A bool `int8` argument still reads as kKvF16 / kKvInt8.)  kKvHybrid is 3, the number conversation snapshots
/// already give K8V4.
enum KvFormat : int { kKvF16 = 0, kKvInt8 = 1, kKvQ4 = 2, kKvHybrid = 3 };

/// K8V4's halves as the single-format append kernels see them, so a hybrid layer's host copy (and the prompt path's
/// staging pool) is written by the same calls that write its VRAM pools: K is "int8 whose V is K", V is "q4_0 whose
/// K is V" - the folded duplicate the hybrid appends already make (layer.cpp).  Both fields of a half point at the
/// same array on purpose: the kernels test the K-side pointer for presence and pick K or V per lane.
inline KvHostPools kv_hybrid_k_half(const KvHostPools& h) {
    KvHostPools r;
    r.k_q = h.k_q; r.v_q = h.k_q; r.k_scale = h.k_scale; r.v_scale = h.k_scale;
    return r;
}
inline KvHostPools kv_hybrid_v_half(const KvHostPools& h) {
    KvHostPools r;
    r.k_q4 = h.v_q4; r.v_q4 = h.v_q4;
    return r;
}

/// The residency map of a streamed layer, all device memory at fixed addresses (the graphs bake them in).
struct KvStreamMap {
    int32_t* page_table = nullptr;  ///< (n_blocks,) block -> slot, or -1
    int32_t* slot_block = nullptr;  ///< (n_slots,) slot -> block, or -1
    int32_t* slot_stamp = nullptr;  ///< (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;    ///< (n_slots,) clock reference bit
    int32_t* ctl = nullptr;         ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;  ///< (n_slots,)
    int32_t* miss_slot = nullptr;   ///< (n_slots,)
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
};

inline constexpr int kKvCtlInts = 34;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls; [10..30] r5 F5 STRATA_KV_RESOLVE_PROF; [31] resident prefix; u64 at [32] fast calls
inline constexpr int kKvCtlResident = 31;   ///< r5 F5: blocks [0, ctl[31]) are resident (STRATA_KV_RESIDENT_FAST)
/// Bytes of the map's arrays besides the page table (which the state already has): 5 per-slot ints + ctl.
inline uint64_t kv_stream_map_bytes(int64_t n_slots) { return (uint64_t) n_slots * 4 * 5 + kKvCtlInts * 4; }

/// Every block evicted: page table all -1, slots free, counters zero.
void kv_stream_reset(const KvStreamMap& m, void* stream);

/// r5 F5 (STRATA_KV_RESIDENT_FAST, default on): the map of a sequence whose slots are current for its first
/// `blocks` blocks - a NEW sequence (nothing written yet: pass n_slots), or one whose slots were just refilled from
/// the host copy - with blocks [0, w) resident in slots 0..w-1, w = min(blocks, n_slots), the rest as kv_stream_reset.
/// The resolve then ends at once while a window's selection stays below w.  Returns w (0 = the switch is off: a plain
/// kv_stream_reset was done).
int64_t kv_stream_reset_resident(const KvStreamMap& m, int64_t blocks, void* stream);
bool kv_stream_resident_fast();
/// Test hook: 1 / 0 forces STRATA_KV_RESIDENT_FAST, -1 = the environment.
void kv_stream_set_resident_fast(int on);

/// Make every block named by the selections of `n_q` queries resident (ids [n_q][cap], width from
/// steps[q * kStepCount + kStepWidth]). Capturable. `n_slots` must hold the distinct blocks of one call
/// (n_q x (cap / page_size + 2)); a call that cannot sets ctl[3] (see `kv_stream_counters`).
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream);

/// Batch windows (STRATA_KV_RESOLVE_MULTI, default on; =0 one kv_stream_resolve per slot): up to kKvResolveMax
/// slots' resolves in one launch (a block per slot) and their copies in one more.  The same claims and copies.
inline constexpr int kKvResolveMax = 8;
struct KvResolveItem {
    KvStreamMap map;
    QsaAttnPools slots;
    KvHostPools host;
    const int32_t* ids = nullptr;
    const int32_t* steps = nullptr;
    int64_t n_q = 0;
};
void kv_stream_resolve_multi(const KvResolveItem* items, int n, int fmt, int64_t cap, const QsaShapes& s, void* stream);

/// The static ring table `block -> block % n_slots`.
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream);

/// Copy blocks [b0, b1) of the host copy into the pool pages `page_table` names (host-side table `phys(b)`
/// computed as `b % n_slots`: the ring restore). Not capturable.
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream);

/// Copy the first `n_blocks` blocks of the host copy into a fully resident (identity-layout) pool: the prompt
/// path's staging of one layer. Not capturable (DMA).
void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream);

/// #579 #613 (HIP A/B, STRATA_KV_HOST_DMA=1): the reverse of kv_stage_from_host for blocks [b0, b1) - the staging
/// pool's blocks into the host copy, by DMA, so the prompt path's append need not write host memory from a kernel.
/// Not capturable.
void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream);

/// Test hook (dec3 D5): 1 / 0 forces the resolve's batched lookups on / off, -1 = STRATA_KV_RESOLVE_ILP (default on).
void kv_stream_set_resolve_ilp(int on);
struct KvStreamCounters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
    // r5 F5 STRATA_KV_RESOLVE_PROF=1 only (else 0): resolve phases and the copy kernel, ns summed over calls
    uint64_t lookup_ns = 0, sweep_ns = 0, table_ns = 0, sweep_steps = 0, miss_calls = 0, copy_ns = 0, gap_ns = 0, fresh = 0;
    uint64_t fast_calls = 0;   ///< r5 F5: calls that ended on the resident-prefix fast path (always counted)
    int64_t resident = 0;      ///< r5 F5: the resident prefix in blocks (ctl[kKvCtlResident])
};
/// Test hook (r5 F5, qsa_front_bench): evict the `n` blocks listed in device memory (their slots become free).
void kv_stream_test_evict(const KvStreamMap& m, const int32_t* blocks, int n, void* stream);
/// Synchronous read of the counters (debug and the end-of-request summary).
KvStreamCounters kv_stream_counters(const KvStreamMap& m);

/// Bytes of one block (page) of K and V together.
uint64_t kv_block_bytes(const QsaShapes& s, int fmt);

}  // namespace strata::kernels
