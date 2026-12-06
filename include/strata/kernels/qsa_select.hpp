// include/strata/kernels/qsa_select.hpp - plan v0.3 P5/P7: the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel): ~0.1-0.2 ms per query at 32K,
// once per QSA layer and token - 1-2 ms of a decode token and most of a 32K prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.  On sm_90+
//                      a call of up to 16 queries runs it on a cluster of 8 CTAs per query: the same ids.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdint>

namespace strata::kernels {

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
/// Batch windows: query q's own indexer keys - pooled[q], dead[q] (q < n <= kWindowMaxT; the kernel takes 8 a launch).
struct QsaScoreRows {
    const float* pooled[kWindowMaxT] = {};
    const float* dead[kWindowMaxT] = {};
    int n = 0;
};
/// qsa_block_scores for up to 8 queries of DIFFERENT sequences in one launch (the multi kernel, per query its own
/// keys; the same arithmetic in the same order: bit-identical scores).
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
/// Test hook (dec3 D5): 1 / 0 forces the decode call's pair-parallel scorer on / off, -1 = STRATA_SCORES_PAIRS.
void qsa_set_scores_pairs(int on);
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1);   ///< perf-review C-1: > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)

/// qsa_block_scores for `nq` queries of different slots, query i scoring its own slot's keys (pooled[i], dead[i]; host
/// arrays of device pointers): one launch whose blocks each compute exactly what the single-query call computes.
/// False (nothing launched) where that call would run another kernel (nq > 8, STRATA_SCORES_MULTI=0): loop instead.
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream);
/// QSAROWS (docs/QSAROWS.md): block_scores_multi_kernel's scores for a call of up to 4 queries, bit for bit, with the
/// queries in registers and the four heads reduce-scattered (six shuffles instead of twenty a block and query).
/// qsa_block_scores takes it with STRATA_QSA_ROWS=1; false (nothing launched) above 4 queries or on another geometry.
/// For qsa_rows_bench's parity and timing it is callable on its own.
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
/// On AMD it is the gfx12 (RDNA4) WMMA kernel (a three-way bf16 split, six products); false on any other AMD target.
/// On CUDA below sm_80 (no TF32 tensor cores) it is an FP32 tiled kernel, also not bitwise, and only with STRATA_SELECT_SIMT=1 (otherwise false).
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);   ///< > 0: no query of the call has more than this many blocks (n_bid + 1;
                                                   ///< the same contract as qsa_block_scores's). The register kernel is
                                                   ///< chosen by this, not by the capacity max_blocks (a long
                                                   ///< --max-context otherwise sends every short prompt to the slow one).
                                                   ///< CUDA uses the bound only on sm_75; HIP keeps its existing policy.
                                                   ///< Omit it for captured graphs whose context can grow after capture.
/// The same ids on a thread-block cluster of 8 CTAs per query (sm_90+, CUDA; S19). qsa_block_topk takes it for calls
/// of up to 16 queries unless STRATA_QSA_CLUSTER=0. False (nothing launched) where it cannot run: HIP, a card or a
/// build below sm_90, or a capacity whose keys do not fit one cluster's shared memory. Capturable.
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
/// The original kernel (256 threads, one shared histogram, keys read from memory on every radix pass), for tests and
/// STRATA_TOPK_OLD=1: the same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

/// The long-context decode select (the verifier's STRATA_SELECT_LONG=1 windows; every CUDA build since r5 F2, on by
/// default on sm_120 through nv_defaults.cpp; HIP / Metal: the plain calls).  qsa_block_topk_long: qsa_block_topk's ids; a call with
/// `multi_scratch` (qsa_topk_multi_scratch_ints(nq) device ints, one call at a time per scratch, no initial value), no
/// active count and <= 16 queries runs several CTAs per query (block_topk_multi_*: STRATA_TOPK_MULTI=0 off, =1 on any
/// card, default compute capability 6.x past the register kernel's reach); otherwise it is qsa_block_topk.
/// qsa_block_scores_long: qsa_block_scores's bits; a call of <= 8 queries with no active count runs
/// block_scores_dx_kernel (STRATA_SCORES_DX=0 off, =1 on any card, default compute capability 6.x); otherwise it is
/// qsa_block_scores.
void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch);
void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks);
/// Device ints a qsa_block_topk_long call of `nq` queries may use as multi_scratch (0 on a build without the multi-CTA
/// path: pass null).
int64_t qsa_topk_multi_scratch_ints(int64_t nq);
/// r5 F2: host calls so far that launched block_scores_dx_kernel (a captured call counts once; 0 on HIP)
int64_t qsa_scores_dx_launches();

/// STRATA_SELECT_TWO_PASS=1 (the prompt path, CUDA sm_80+; the bound and the rule: qsa_two_pass.hpp).  A scores row
/// that qsa_block_topk turns into exactly the ids of qsa_block_scores_tc's row: every block is scored once in
/// single-pass TF32, the blocks whose error bound reaches the query's top-k cut-off are scored again with
/// qsa_block_scores_tc's own 3xTF32 arithmetic (bit for bit), and a query whose bound cannot be settled has its
/// 16-query tile scored again in full.  The kept blocks hold their single-pass score, so the row is NOT
/// qsa_block_scores_tc's: it is for qsa_block_topk only.  `scratch` (qsa_two_pass_scratch_bytes(nq_cap, max_blocks),
/// 16-byte aligned) holds the key norms qsa_two_pass_keys wrote for this layer and chunk.  False (nothing launched):
/// the switch is off, HIP, a card or STRATA_QSA_WARP where qsa_block_scores_tc would not run its tensor-core kernel,
/// another geometry, nq > nq_cap, too little scratch.
bool qsa_two_pass_on();             ///< STRATA_SELECT_TWO_PASS=1, read once (HIP: false; prints once where unused)
bool qsa_two_pass_check_on();       ///< STRATA_SELECT_TWO_PASS_CHECK=1, read once (a diagnostic, see qsa_two_pass_check)
int64_t qsa_two_pass_min_blocks();  ///< STRATA_SELECT_TWO_PASS_MIN (blocks), read once; default two_pass::kMinBlocksDefault
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
/// Once per layer and chunk, after the indexer appends and before the calls: the norms of the pooled keys [0, n_blocks).
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream);
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks);
/// STRATA_SELECT_TWO_PASS_CHECK: right after a two-pass call and its qsa_block_topk, against today's row and ids for
/// the same queries (ref_scores from qsa_block_scores_tc, ref_ids from qsa_block_topk on them): counts the queries
/// whose ids differ, the scored-again blocks whose score is not today's bit for bit, and the kept blocks whose
/// single-pass score lies outside the bound (two_pass::Stat).
void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);
/// The counters (two_pass::kStatCount of them, this device), read on `stream` (synchronized); reset: zeroed after.
bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);

/// STRATA_QSA_I8=1 (prompt path, CUDA sm_80+): the block scores on int8 tensor cores (i8x6: each row as 24-bit fixed
/// point in three byte planes with one fp32 scale, six IMMA products; FP32-level accuracy, not qsa_block_scores_tc's
/// bits).  qsa_i8_mode(): 1 when on (read once).  `scratch` (qsa_i8_scratch_bytes(nq_cap, max_blocks), 256-byte
/// aligned) holds the key planes qsa_i8_keys wrote once per layer and chunk for blocks [0, n_blocks) and the query planes
/// of the current call.  qsa_block_scores_i8: the scores of blocks < n_bid (as qsa_block_scores_tc) + the tail block by
/// the warp kernel's arithmetic; false (nothing launched) when off, HIP, another geometry, nq > nq_cap, too little scratch.
int qsa_i8_mode();
bool qsa_i8_check_on();   ///< STRATA_QSA_I8_CHECK=1: compare with qsa_block_scores_tc's row and ids (diagnostic)
uint64_t qsa_i8_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
bool qsa_i8_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                 uint64_t scratch_bytes, void* stream);
bool qsa_block_scores_i8(const float* dead, const float* q_idx, const int32_t* steps, int64_t nq, int64_t nq_cap,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* scratch, uint64_t scratch_bytes,
                         void* stream, int64_t active_blocks);
/// The check: queries, queries whose ids differ, i8 cells missing from the reference selection, cells compared, and the
/// largest |score - ref| / (the query's top ref score) as float bits; read (and reset) with qsa_i8_stats.
void qsa_i8_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                  const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, void* stream);
bool qsa_i8_stats(unsigned long long* out, bool reset, void* stream);

}  // namespace strata::kernels
