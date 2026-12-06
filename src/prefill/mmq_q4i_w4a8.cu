// src/prefill/mmq_q4i_w4a8.cu - Q4I (ggml type 99) MMQ with 8-bit activations: mmq_nvfp4_w4a8.cu's instance on Q4I blocks.
//
// Q4I is NVFP4's block (4 scale bytes + 32 bytes of nibbles, the same order, include/strata/quant/q4i.hpp), so mmq.cuh's
// int8 NVFP4 path multiplies it unchanged once its tile loader decodes Q4I: the levels c - 8 (not the doubled E2M1 values)
// and the signed E4M3 scale (not halved) - STRATA_NVFP4_TILE_VALS / _SCALE below.  Everything else (tile configs,
// q8_1 activations, the int8 tensor-core / dp4a dot, the K over-read) is NVFP4's, so the instance is GGML_TYPE_NVFP4's
// and the host passes NVFP4 as the type (moe_mmq.cu, mmq_cfg_type).  As in the W4A8 unit, Blackwell's FP4 MMA is hidden
// (Q4I has no FP4 form) and the two non-static templates are renamed so the linker cannot fold them with another unit's.
#include "common.cuh"
#include "strata/quant/q4i.hpp"

#undef BLACKWELL_MMA_AVAILABLE
#define blackwell_mma_available(cc) false
#define STRATA_MMQ_XPTR 1
#define STRATA_MMQ_YPIPE 1
#define STRATA_MMQ_XPREF 1   // the weight tile fetched one iteration ahead (mmq-load-tiles.cuh strata_xpref_nvfp4)
#define STRATA_MMQ_COMPACT 1   // MoE: a block per live tile, the empty tiles of the max-rows grid at the end (mmq.cuh)
#define mul_mat_q_switch_J strata_q4i_mul_mat_q_switch_J
#define mul_mat_q_case strata_q4i_mul_mat_q_case

static __device__ __forceinline__ int2 strata_q4i_tile_vals(const uint32_t q) {
    return make_int2(strata::quant::q4i_levels4((int) (q & 0x0F0F0F0Fu)), strata::quant::q4i_levels4((int) ((q >> 4) & 0x0F0F0F0Fu)));
}
#define STRATA_NVFP4_TILE_VALS(q)  strata_q4i_tile_vals((uint32_t) (q))
#define STRATA_NVFP4_TILE_SCALE(d) strata::quant::q4i_e4m3_to_f32(d)

#include "mmq_vendor/mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_NVFP4);

namespace strata::prefill::mmq {
void run_q4i_w4a8(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s, const void* const* w, int n) {
    strata_mmq_xptr xp{};   // w: each expert's weights where they lie (null: a + z x stride, as gathered)
    for (int i = 0; w != nullptr && i < n; ++i) xp.p[i] = (const char*) w[i];
    strata_mmq_xp_host = xp;
    mmq_args a4 = a;
    a4.type_x = GGML_TYPE_NVFP4;   // the instance's type (the same block geometry)
    a4.y_scale = nullptr;          // q8_1 activations: no FP4 row scale
    strata_q4i_mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, a4, s);
    strata_mmq_xp_host = strata_mmq_xptr{};
}
}  // namespace strata::prefill::mmq
