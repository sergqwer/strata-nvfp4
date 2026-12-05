// include/strata/kernels/qsa_tile_attn.hpp - the prompt path's QSA attention over the UNION of a query tile's selections.
//
// qsa_prompt_attn_batch runs one block per (query, KV head): every query reads its own ~2048 selected cells, and on a
// geometry with G = 8 query heads per KV head (Qwen4) its m16 tiles carry 8 real rows of 16.  Neighbouring queries
// select nearly the same cells (Qwen4 at 8-16K: 8 consecutive queries select 4.5-4.9K distinct cells of their
// 16.4K), so this kernel takes TQ = 64 / G queries per block (4 warps x 16 rows, G in {8, 16}), walks the union of their
// selected cells once, in 4-cell blocks with a per-(cell, query) mask, and computes q.k and p.v on FP16 tensor cores
// (K and V enter as their exact int8 codes; the K scale per 64 dims multiplies the FP32 partial, the V scale is folded
// into p).  q and p are FP16 (FlashAttention's precision class), so the result is not bitwise the per-query kernel's.
// The union is built inside the block from the sorted per-query cell lists (window by window: a bitmap of 4-cell
// blocks, compacted), so it needs no scratch memory.
#pragma once

#include "strata/kernels/qsa_decode_attn.hpp"
#include <cstdint>

namespace strata::kernels {

/// The same arguments and output as qsa_prompt_attn_batch.  Returns false (nothing launched) where it does not apply:
/// STRATA_QSA_TILE=0, a geometry whose 16 rows do not hold whole queries (16 % G != 0, e.g. Flash-Next's G = 12) or
/// G < 8, KV that is not int8 with FP16 scales (q4_0, hybrid, fp8, fp16), a page size that is not a multiple of 4, or a
/// card below sm_80.
bool qsa_tile_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                   const QsaShapes& s, float* attn, int64_t n_q, void* stream);

}  // namespace strata::kernels
