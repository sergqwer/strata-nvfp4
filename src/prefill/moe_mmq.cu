// src/prefill/moe_mmq.cu - see include/strata/prefill/moe_mmq.hpp.  llama.cpp's MMQ (ggml-cuda, MIT) is compiled
// from the pinned llama.cpp checkout the build already takes ggml from; src/prefill/ggml_cuda_host.cu supplies the
// few host symbols of ggml-cuda.cu it references.
#include "strata/prefill/moe_mmq.hpp"
#include "strata/core/emulate.hpp"

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#if defined(STRATA_MMQ_TAB) && !defined(__HIPCC__)
#include "moe_mmq_tab.hpp"   // declarations only: the tab kernels live in the per-type mmq-tab-*.cu TUs
#endif
#include "strata/prefill/moe_fused.hpp"   // kMoeEmbd, kMoeFF: the compiled geometry's widths
#include "strata/prefill/moe_iq4_w4a8.hpp"

#include "strata/prefill/mmq_kq_abi.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::mmq {
namespace {
// The Gyro trellis types (ids 144-146) are outside the type table of an upstream ggml (indexed by the id): their block
// geometry is known here (128 weights; 34 / 26 / 30 bytes), everything else asks ggml.
inline bool is_tq(int t) { return t >= 144 && t <= 149; }   // 144-146 TQ/TQK, 147-149 the pair trellis (Gyro-L)
inline int64_t type_blck(int t) { return is_tq(t) ? 128 : (int64_t) ggml_blck_size((ggml_type) t); }
inline size_t type_bytes(int t) {
    return t == 144 ? 34 : t == 145 ? 26 : t == 146 ? 30 : t == 147 ? 42 : t == 148 ? 50 : t == 149 ? 58
                                                                                     : ggml_type_size((ggml_type) t);
}
inline const char* type_label(int t) {
    return t == 144 ? "tq2_t" : t == 145 ? "tqk6" : t == 146 ? "tqk7"
         : t == 147 ? "tqp5" : t == 148 ? "tqp6" : t == 149 ? "tqp7" : ggml_type_name((ggml_type) t);
}
// Q4I (99) runs NVFP4's int8 MMQ instance (mmq_q4i_w4a8.cu: the same block, its own tile decode), so its tile configs, q8_1
// layout and activation quantizer are NVFP4's; it is never an FP4-activation product (w4a4 / w4a4x2 are NVFP4's only)
inline ggml_type cfg_t(int t) { return t == GGML_TYPE_Q4I ? GGML_TYPE_NVFP4 : (ggml_type) t; }
}  // namespace
#if defined(STRATA_KQ_DSO)
namespace kq {
int abi_args_size() { return (int) sizeof(mmq_args); }
}  // namespace kq
#endif
namespace {
#if defined(STRATA_MMQ_KQUANTS)
// MODEL-UPDATE Phase 1: the K-quant products through MMQ are opt-in at run time (STRATA_MMQ_KQ=1); on CUDA their
// kernels are the strata_kq library (mmq_kq_loader.cpp), opened only then
bool kq_ok() {
#if defined(STRATA_KQ_DSO)
    return kq::available();
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMQ_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
#endif
}
#endif

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
// swiglu_kernel (n_ff 640), then quantize_mmq_q8_1<D4>'s rows of its output, in one pass: a block per row (128
// threads, 4 values each, blockIdx.y the row's 512-value half), H never stored.  Each value is swiglu_kernel's
// expression and each 32-value block quantize_mmq_q8_1's (the same unit and flags: the same bits).
template <bool IL>
__global__ void __launch_bounds__(128) swiglu_quant_kernel(const float* __restrict__ gu, block_q8_1_mmq* __restrict__ y,
                                                           int64_t rows) {
    constexpr int64_t n_ff = 640, ne0 = 1024;   // the padded row: pad512(640)
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;
    const int64_t r = blockIdx.x;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < n_ff) {
        const float* row = gu + r * 2 * n_ff;
        float4 g4, u4;
        if constexpr (IL) {   // gate 2k, up 2k + 1
            const float4 a = *reinterpret_cast<const float4*>(row + 2 * i0), b = *reinterpret_cast<const float4*>(row + 2 * i0 + 4);
            g4 = make_float4(a.x, a.z, b.x, b.z);
            u4 = make_float4(a.y, a.w, b.y, b.w);
        } else {
            g4 = *reinterpret_cast<const float4*>(row + i0);
            u4 = *reinterpret_cast<const float4*>(row + n_ff + i0);
        }
        xi.x = g4.x / (1.0f + __expf(-g4.x)) * u4.x;
        xi.y = g4.y / (1.0f + __expf(-g4.y)) * u4.y;
        xi.z = g4.z / (1.0f + __expf(-g4.z)) * u4.z;
        xi.w = g4.w / (1.0f + __expf(-g4.w)) * u4.w;
    }
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 32 / 8; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    const float d_inv = 127.0f / amax;
    char4 c;
    c.x = roundf(xi.x * d_inv);
    c.y = roundf(xi.y * d_inv);
    c.z = roundf(xi.z * d_inv);
    c.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;
    const int64_t k_block = i0 / QK8_1_MMQ, iqs = i0 % QK8_1_MMQ;
    block_q8_1_mmq* yb = y + k_block * rows + r;
    reinterpret_cast<char4*>(yb->qs)[iqs / 4] = c;
    if (iqs % 32 == 0) yb->d4[iqs / 32] = d;
}
#endif

// strata-nvfp4 (#1525 fusion): the fused SwiGLU + q8_1 quantize of the down product's H (needs ggml-cuda's block_q8_1_mmq,
// so it stays here; swiglu_scaled_kernel itself moved to moe_helpers.cu with upstream's helpers)
// swiglu_scaled_kernel, quantize_mmq_q8_1<D4>'s rows of its output and down_row_scales_kernel in one pass: a block per
// row (128 threads, 4 values each, blockIdx.y the row's 512-value half), H never stored.  Each value is
// swiglu_scaled's expression and each 32-value block quantize_mmq_q8_1's (the same unit and flags: the same bits).
// sd (null: none) gets the row's s_down.
struct TailPtrs {
    const float* p[kGatherGroupMax];   // expert q's {s_gate, s_up, s_down, 0}
};
__global__ void __launch_bounds__(128) swiglu_quant_kernel(const float* __restrict__ gu, block_q8_1_mmq* __restrict__ y,
                                                           int64_t rows, const int32_t* __restrict__ bounds, int n,
                                                           const TailPtrs tp, int64_t row0, float* __restrict__ sd,
                                                           const int64_t n_ff) {
    const int64_t ne0 = (n_ff + 511) / 512 * 512;   // the padded row: pad512(n_ff) (Flash-Next 640 -> 1024, Qwen4 512 -> 512)
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;
    const int64_t r = blockIdx.x, ra = row0 + r;
    int q = 0;
    while (q + 1 < n && ra >= bounds[q + 1]) ++q;
    const float* tails = tp.p[0];   // tp.p[q] by selects: a parameter array indexed per thread is copied to the stack
#pragma unroll
    for (int i = 1; i < kGatherGroupMax; ++i)
        if (i == q) tails = tp.p[i];
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < n_ff) {
        const float* row = gu + r * 2 * n_ff;
        const float4 g4 = *reinterpret_cast<const float4*>(row + i0), u4 = *reinterpret_cast<const float4*>(row + n_ff + i0);
        const float sg = tails[0], su = tails[1];
        float g, u;
        g = g4.x * sg; u = u4.x * su; xi.x = g / (1.0f + __expf(-g)) * u;
        g = g4.y * sg; u = u4.y * su; xi.y = g / (1.0f + __expf(-g)) * u;
        g = g4.z * sg; u = u4.z * su; xi.z = g / (1.0f + __expf(-g)) * u;
        g = g4.w * sg; u = u4.w * su; xi.w = g / (1.0f + __expf(-g)) * u;
    }
    if (sd != nullptr && i0 == 0) sd[r] = tails[2];
    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = 32 / 8; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    const float d_inv = 127.0f / amax;
    char4 c;
    c.x = roundf(xi.x * d_inv);
    c.y = roundf(xi.y * d_inv);
    c.z = roundf(xi.z * d_inv);
    c.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;
    const int64_t k_block = i0 / QK8_1_MMQ, iqs = i0 % QK8_1_MMQ;
    block_q8_1_mmq* yb = y + k_block * rows + r;
    reinterpret_cast<char4*>(yb->qs)[iqs / 4] = c;
    if (iqs % 32 == 0) yb->d4[iqs / 32] = d;
}

#if defined(__HIPCC__)   // #820: only the HIP dense-MMQ path (Gemm::native_mmq) uses these two
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__ushort_as_half(x[i]));
}

__global__ void set_bounds_kernel(int32_t* d, int32_t rows) {
    d[0] = 0;
    d[1] = rows;
}

#endif

unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

#if defined(STRATA_MMQ_TAB) && !defined(__HIPCC__)
// STRATA_MMQ_DIRECT: a group's guards (y < g.n, byte stores) and its two zero tails (y == g.n: gate/up, y == g.n + 1:
// down; uint4 stores when `tail16`, which the host checked: both pointers and the size 16-byte aligned).  Only in a
// STRATA_MMQ_TAB build: the engine loads every kernel at start (EAGER), so a build without it keeps today's image.
__global__ void prep_group_kernel(GuardTab g, int64_t guard, uint8_t* tail_gu, uint8_t* tail_d, int64_t tail, bool tail16) {
    const int y = (int) blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (y < g.n) {
        if (i < guard) g.p[y][i] = 0;
        return;
    }
    uint8_t* t = y == g.n ? tail_gu : tail_d;
    if (t == nullptr) return;
    if (tail16) {
        if (i < tail / 16) ((uint4*) t)[i] = make_uint4(0, 0, 0, 0);
    } else if (i < tail) {
        t[i] = 0;
    }
}

// the pointer-table MMQ per type: the native packs' nine types (CMake's _strata_mmq_tab_types, all of them checked
// bit for bit by prefill_mmq_tab_test).  false: no instance - the optional Q5_0 and K-quant experts keep the gather
bool run_tab(ggml_backend_cuda_context* ctx, const mmq_args* a, const mmq_x_tab* tab, cudaStream_t s) {
    const ggml_type t = a ? a->type_x : GGML_TYPE_COUNT;
#define STRATA_TAB_CASE(T) case T: return ctx == nullptr || mul_mat_q_tab_case<T>(*ctx, *a, *tab, s)
    switch (t) {
        STRATA_TAB_CASE(GGML_TYPE_Q2_0);
        STRATA_TAB_CASE(GGML_TYPE_IQ2_XXS);
        STRATA_TAB_CASE(GGML_TYPE_IQ2_XS);
        STRATA_TAB_CASE(GGML_TYPE_IQ2_S);
        STRATA_TAB_CASE(GGML_TYPE_IQ3_XXS);
        STRATA_TAB_CASE(GGML_TYPE_IQ3_S);
        STRATA_TAB_CASE(GGML_TYPE_IQ4_NL);
        STRATA_TAB_CASE(GGML_TYPE_IQ4_XS);
        STRATA_TAB_CASE(GGML_TYPE_Q8_0);
        default: return false;
    }
#undef STRATA_TAB_CASE
}
// whether run_tab has an instance for type t (no launch)
bool tab_has_type(int t) {
    mmq_args a{};
    a.type_x = (ggml_type) t;
    return run_tab(nullptr, &a, nullptr, nullptr);
}
#else
bool run_tab(ggml_backend_cuda_context*, const mmq_args*, const void*, cudaStream_t) {
    std::fprintf(stderr, "prefill mmq: this build has no pointer-table MMQ (STRATA_MMQ_TAB)\n");
    std::exit(1);
}
bool tab_has_type(int) { return false; }
#endif

}  // namespace

// mmq_nvfp4_w4a8.cu: mmq.cuh's int8 NVFP4 path, compiled for this GPU with Blackwell's FP4 MMA hidden
// (w: n pointers, each expert's weights where they lie - null: a.x + z x its stride, as gathered)
void run_nvfp4_w4a8(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s, const void* const* w = nullptr,
                    int n = 0);
// mmq_q8_0_xp.cu: Q8_0 with the experts where they lie (w non-null)
void run_q8_0_xp(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s, const void* const* w, int n);
// mmq_q4i_w4a8.cu: Q4I experts on the NVFP4 W4A8 instance (gathered, or where they lie when w is non-null)
void run_q4i_w4a8(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s, const void* const* w = nullptr,
                  int n = 0);
// mmq_nvfp4_w4a4.cu (the one unit built for 12xa): FP4 x FP4 and its activation quantizer, if this card runs it
bool w4a4_available();
void run_nvfp4_w4a4(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s);
void quantize_nvfp4_w4a4(const float* x, const int32_t* ids, void* xq, float* yscale, bool aligned, int64_t cols,
                         int64_t ld, int64_t rows, int64_t padded, cudaStream_t s);
// mmq_nvfp4_a44.cu (12xa too): two FP4 activation terms through the FP4 MMA, and their quantizer
bool a44_available();
void run_nvfp4_a44(ggml_backend_cuda_context& ctx, const mmq_args& a, cudaStream_t s, const void* const* w = nullptr,
                   int n = 0, const int32_t* y_rows = nullptr);
void quantize_nvfp4_x2(const float* x, const int32_t* ids, void* xq, float* yscale, int64_t cols, int64_t ld,
                       int64_t rows, int64_t padded, cudaStream_t s);
void quantize_nvfp4_x2_scatter(const float* x, const int32_t* slot, void* xq, float* yscale, int64_t cols, int64_t ld,
                               int64_t tokens, int k_used, int64_t padded, cudaStream_t s);
// w4a4x2: the products whose K is at least this take two FP4 terms (gate/up, K 2560); below it w4a8 (down, K 640:
// two FP4 passes there, 0.206 ms, lose to w4a8's 0.185 at 32K - mmq_expert_bench)
constexpr int64_t kX2MinK = 2048;
bool x2_mode();

// moe_helpers.cu's q8_bytes counts block_q8_1_mmq rows of 144 bytes for 4 x QK8_1 = 128 values
static_assert(sizeof(block_q8_1_mmq) == 144 && QK8_1 == 32, "moe_helpers.cu: kQ8_1MmqBytes / kQK8_1");

bool built() { return true; }

Nvfp4Mode nvfp4_mode() {
    static const Nvfp4Mode m = [] {
        // the fork's default: w4a4x2 (falls back to w4a8 without sm_120a).  8 prompts (250 tokens - 32K) against a
        // high-precision reference, with the IMMA attention and the chunked recurrence: first-token KL median 0.0026
        // against w4a8's 0.0025, the same top token, the 32 greedy tokens the reference's on 7 of 8 (w4a8: 6)
        const char* e = std::getenv("STRATA_PREFILL_NVFP4");
        if (e == nullptr || std::strcmp(e, "w4a4x2") == 0) return Nvfp4Mode::W4A4X2;
        if (std::strcmp(e, "w4a8") == 0) return Nvfp4Mode::W4A8;
        if (std::strcmp(e, "w4a4") == 0) return Nvfp4Mode::W4A4;
        if (std::strcmp(e, "fp16") == 0) return Nvfp4Mode::FP16;
        std::fprintf(stderr, "STRATA_PREFILL_NVFP4=%s: expected w4a8, w4a4, w4a4x2 or fp16\n", e);
        std::exit(1);
    }();
    return m;
}

bool supported(int t) {
    switch ((ggml_type) t) {
        case GGML_TYPE_Q2_0:
#ifdef STRATA_ORCA_Q4KS_MMQ
        case GGML_TYPE_Q5_0:   // #296 (Q4_K and Q5_1: STRATA_MMQ_KQUANTS)
#endif
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:   // the draft layer's dense matrices (E-9)
#ifdef STRATA_MMQ_TQ
        case GGML_TYPE_TQ2_T: case GGML_TYPE_TQK6: case GGML_TYPE_TQK7:   // APR experts (agention fork's MMQ)
#endif
#ifdef STRATA_MMQ_TQP   // a ggml with the pair-trellis types (the overlay, or an agention tree that has their instances)
        case GGML_TYPE_TQP5: case GGML_TYPE_TQP6: case GGML_TYPE_TQP7:     // Gyro-L pair trellis (types 147-149)
#endif
            return true;
#ifdef STRATA_MMQ_KQUANTS
        // Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF projections (STRATA_DENSE_MMQ)
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q5_1: case GGML_TYPE_Q6_K:
            return kq_ok();
#endif
#if !defined(GGML_USE_HIP)
        case GGML_TYPE_NVFP4:
            return nvfp4_mode() != Nvfp4Mode::FP16;
        case GGML_TYPE_Q4I:   // always W4A8 (STRATA_PREFILL_NVFP4=fp16 does not apply: NVFP4's switch)
            return true;
#endif
        default:
            return false;
    }
}

bool fits(int t, int64_t w_rows) {
    if (!supported(t)) return false;
    // mul_mat_q_case's choice: the "fallback" configs when the rows are not a multiple of 128; then
    // mul_mat_q_switch_J's loop - a tile size whose config exists for this card and fits its shared memory
    const bool fallback = w_rows % 128 != 0;
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const int cc = info.devices[id].cc;
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false;
        for (int J = 8; J <= kMmqTileColsMax && !any; J += kMmqTileColsStep) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(cfg_t((int) t), J, fallback, cc);
            any = c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, cc) <= smpbo;
        }
        if (!any) {
            static bool said[GGML_TYPE_COUNT] = {};
            if (t >= 0 && t < GGML_TYPE_COUNT && !said[t]) {
                said[t] = true;
                std::fprintf(stderr, "strata: prompt kernels: llama.cpp's MMQ has no tile for %s (%lld rows) on GPU %d "
                                     "(cc %d, %zu bytes of shared memory per block): that product takes the non-MMQ path "
                                     "(#420)\n", type_label((int) t), (long long) w_rows, id, cc, smpbo);
            }
            return false;
        }
    }
    return true;
}

namespace {
__global__ void scale_gu_rows_kernel(float* __restrict__ gu, int64_t ld, int64_t n_ff, const int32_t* __restrict__ bounds,
                                     int n, const float* __restrict__ tails, int64_t row0) {
    const int64_t r = row0 + blockIdx.x;
    int q = 0;
    while (q + 1 < n && r >= bounds[q + 1]) ++q;
    const float sg = tails[4 * q], su = tails[4 * q + 1];
    float* row = gu + r * ld;
    for (int64_t k = threadIdx.x; k < 2 * n_ff; k += blockDim.x) row[k] *= k < n_ff ? sg : su;
}
__global__ void scale_down_rows_kernel(float* __restrict__ d, int64_t ld, const int32_t* __restrict__ bounds, int n,
                                       const float* __restrict__ tails) {
    const int64_t r = blockIdx.x;
    int q = 0;
    while (q + 1 < n && r >= bounds[q + 1]) ++q;
    const float sd = tails[4 * q + 2];
    float* row = d + r * ld;
    for (int64_t k = threadIdx.x; k < ld; k += blockDim.x) row[k] *= sd;
}
}  // namespace

bool x2_mode() {
#if defined(GGML_USE_HIP)
    return false;
#else
    if (nvfp4_mode() != Nvfp4Mode::W4A4X2) return false;
    // per device (a layer split can mix cards): the FP4 MMA needs an sm_12x card in a 12x build, else W4A8 - said only
    // when w4a4x2 was asked for (it is the default)
    static int known[64] = {};   // 0 not asked yet, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (known[dev] == 0) {
        known[dev] = !strata::emulated_cc() && a44_available() ? 1 : 2;   // an emulated card is older than sm_120
        if (known[dev] == 2 && std::getenv("STRATA_PREFILL_NVFP4") != nullptr)
            std::fprintf(stderr, "prefill mmq: STRATA_PREFILL_NVFP4=w4a4x2 needs an sm_12x card in a 12x build; W4A8\n");
    }
    return known[dev] == 1;
#endif
}

bool fp4_activations(int t) {
#if defined(GGML_USE_HIP)   // no NVFP4 MMQ on HIP (and no W4A4 unit)
    (void) t;
    return false;
#else
    if (t == GGML_TYPE_NVFP4 && x2_mode()) return true;
    if (t != GGML_TYPE_NVFP4 || nvfp4_mode() != Nvfp4Mode::W4A4) return false;
    static const bool on = [] {
        const bool ok = w4a4_available();
        if (!ok) std::fprintf(stderr, "prefill mmq: STRATA_PREFILL_NVFP4=w4a4 needs an sm_12x card in a 12x build; W4A8\n");
        return ok;
    }();
    return on;
#endif
}

void scale_gu_rows(float* gu, int64_t ld, int64_t n_ff, const int32_t* bounds, int n, const float* tails,
                   int64_t row0, int64_t nrows, void* stream) {
    if (nrows <= 0 || n <= 0) return;
    scale_gu_rows_kernel<<<(unsigned) nrows, 256, 0, (cudaStream_t) stream>>>(gu, ld, n_ff, bounds, n, tails, row0);
    ck(cudaGetLastError(), "scale_gu_rows");
}

void scale_down_rows(float* d, int64_t ld, const int32_t* bounds, int n, const float* tails, int64_t nrows, void* stream) {
    if (nrows <= 0 || n <= 0) return;
    scale_down_rows_kernel<<<(unsigned) nrows, 256, 0, (cudaStream_t) stream>>>(d, ld, bounds, n, tails);
    ck(cudaGetLastError(), "scale_down_rows");
}

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows, void* stream,
              float* yscale, const int32_t* slot, int k_used) {
    if (rows <= 0) return;
    // w4a4x2 (the fork): a token's K rows are the same row of x: its two FP4 terms made once and scattered
    static const bool gather = [] { const char* e = std::getenv("STRATA_QUANT_GATHER"); return e != nullptr && std::atoi(e) != 0; }();
    const bool scatter = slot != nullptr && k_used > 0 && rows % k_used == 0 && !gather;
#if !defined(GGML_USE_HIP)
    if (t == GGML_TYPE_NVFP4 && x2_mode() && cols >= kX2MinK) {   // w4a4x2: two FP4 terms (gate/up)
        if (yscale == nullptr) { std::fprintf(stderr, "prefill mmq: NVFP4 activations need a scale buffer\n"); std::exit(1); }
        if (scatter) quantize_nvfp4_x2_scatter(x, slot, xq, yscale, cols, ld, rows / k_used, k_used, pad512(cols), (cudaStream_t) stream);
        else quantize_nvfp4_x2(x, ids, xq, yscale, cols, ld, rows, pad512(cols), (cudaStream_t) stream);
        ck(cudaGetLastError(), "quantize");
        return;
    }
    if (fp4_activations(t) && !x2_mode()) {
        if (yscale == nullptr) { std::fprintf(stderr, "prefill mmq: NVFP4 activations need a scale buffer\n"); std::exit(1); }
        const bool aligned = ((uintptr_t) x % 32 == 0) && ((size_t) ld * sizeof(float)) % 32 == 0;
        quantize_nvfp4_w4a4(x, ids, xq, yscale, aligned, cols, ld, rows, pad512(cols), (cudaStream_t) stream);
        ck(cudaGetLastError(), "quantize");
        return;
    }
#endif
    (void) yscale;
    (void) scatter;   // q8_1 rows: quantize_scatter (upstream's #1368) scatters them
    quantize_mmq_q8_1_cuda(x, ids, xq, cfg_t(t), cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                           (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize");
}

void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int t, int64_t cols, int64_t ld,
                      int64_t tokens, int k_used, void* stream) {
    if (tokens <= 0 || k_used <= 0) return;
    static const bool gather = [] { const char* e = std::getenv("STRATA_QUANT_GATHER"); return e != nullptr && std::atoi(e) != 0; }();
    if (gather) {
        quantize(x, src, xq, t, cols, ld, tokens * k_used, stream);
        return;
    }
    quantize_scatter_mmq_q8_1_cuda(x, slot, xq, cfg_t(t), cols, ld, pad512(cols), tokens, tokens * k_used, k_used,
                                   (cudaStream_t) stream);
    ck(cudaGetLastError(), "quantize_scatter");
}

Context::Context() {
    int dev = 0;
    cudaGetDevice(&dev);
    ctx_ = new ggml_backend_cuda_context(dev);
}
Context::~Context() { delete (ggml_backend_cuda_context*) ctx_; }

void Context::run(const Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
#if !defined(GGML_USE_HIP)
    // STRATA_IQ4_W4A8=1 (opt-in; =2: the IQ4_NL down products only): IQ4_XS / IQ4_NL products through the pipelined int8
    // kernel of moe_iq4_w4a8.cu where it gives MMQ's tiling-mode bits (sm_80..sm_88, no stream-k split); it declines
    // every other product, and unset this function is unchanged
    if (const int m = iq4_w4a8_mode(); m == 1 || (m == 2 && p.type == GGML_TYPE_IQ4_NL)) {
        if (run_iq4_w4a8(p, stream)) {
            ck(cudaGetLastError(), "iq4 w4a8");
            return;
        }
    }
#endif
    const ggml_type t = (ggml_type) p.type;
    const int64_t qk = type_blck((int) t), bpr = p.w_cols / qk;
    const mmq_args a = {(const char*) p.w, t, (const int*) p.xq, p.ids, p.bounds, p.dst, p.y_scale,
                        p.w_cols, p.w_rows, p.total_rows, bpr, p.total_rows, p.ld_dst,
                        p.n, p.n, p.tab ? 0 : (int64_t) (p.expert_bytes / type_bytes((int) t)), 0, 0,
                        1, 1, 0, 0, 0,
                        p.max_rows, p.max_rows};
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const cudaStream_t s = (cudaStream_t) stream;
    if (p.y_rows != nullptr && !(p.w_ptrs != nullptr && t == GGML_TYPE_NVFP4 && x2_mode() && p.w_cols >= kX2MinK)) {
        std::fprintf(stderr, "prefill mmq: a row table needs an in-place w4a4x2 product\n");
        std::exit(1);
    }
    if (p.tab) {
        if (p.n > kGatherGroupMax) {
            std::fprintf(stderr, "prefill mmq: a pointer table holds at most %d experts (got %d)\n", kGatherGroupMax, p.n);
            std::exit(1);
        }
#if defined(STRATA_MMQ_TAB) && !defined(__HIPCC__)
        mmq_x_tab tab{};
        for (int z = 0; z < p.n; ++z) tab.p[z] = (const char*) p.tab->p[z];
        if (!run_tab(&ctx, &a, &tab, s)) {
            std::fprintf(stderr, "prefill mmq: no pointer-table MMQ for %s with %lld rows\n", type_label((int) t),
                         (long long) p.w_rows);
            std::exit(1);
        }
#else
        run_tab(&ctx, &a, nullptr, s);
#endif
        ck(cudaGetLastError(), "mul_mat_q (pointer table)");
        return;
    }
    if (p.w_ptrs != nullptr) {   // each expert where it lies (direct_ok decided the type and mode)
        if (p.n > kGatherGroupMax || !direct_ok(p.type)) {
            std::fprintf(stderr, "prefill mmq: type %d over %d experts cannot be read in place\n", p.type, p.n);
            std::exit(1);
        }
#if !defined(GGML_USE_HIP)
        if (t == GGML_TYPE_Q8_0) {
            run_q8_0_xp(ctx, a, s, p.w_ptrs, p.n);
        } else if (t == GGML_TYPE_Q4I) {
            run_q4i_w4a8(ctx, a, s, p.w_ptrs, p.n);
        } else if (x2_mode() && p.w_cols >= kX2MinK) {
            mmq_args ay = a;
            if (p.y_rows != nullptr) ay.ncols_y = p.y_count;   // the activation buffer's rows (the layout's stride)
            run_nvfp4_a44(ctx, ay, s, p.w_ptrs, p.n, p.y_rows);
        } else {
            mmq_args a8 = a;
            if (x2_mode()) a8.y_scale = nullptr;   // q8_1 rows below kX2MinK, as below
            run_nvfp4_w4a8(ctx, a8, s, p.w_ptrs, p.n);
        }
#endif
        ck(cudaGetLastError(), "mul_mat_q");
        return;
    }
    switch (t) {
#ifdef STRATA_ORCA_Q4KS_MMQ
        case GGML_TYPE_Q5_0: mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, a, s); break;
#endif
        case GGML_TYPE_Q2_0: mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XS: mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_S: mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, a, s); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ3_S: mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, a, s); break;
        case GGML_TYPE_IQ4_NL: mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, a, s); break;
        case GGML_TYPE_IQ4_XS: mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, a, s); break;
        case GGML_TYPE_Q8_0: mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s); break;
#ifdef STRATA_MMQ_TQ
        case GGML_TYPE_TQ2_T: mul_mat_q_case<GGML_TYPE_TQ2_T>(ctx, a, s); break;
        case GGML_TYPE_TQK6: mul_mat_q_case<GGML_TYPE_TQK6>(ctx, a, s); break;
        case GGML_TYPE_TQK7: mul_mat_q_case<GGML_TYPE_TQK7>(ctx, a, s); break;
#endif
#ifdef STRATA_MMQ_TQP
        case GGML_TYPE_TQP5: mul_mat_q_case<GGML_TYPE_TQP5>(ctx, a, s); break;
        case GGML_TYPE_TQP6: mul_mat_q_case<GGML_TYPE_TQP6>(ctx, a, s); break;
        case GGML_TYPE_TQP7: mul_mat_q_case<GGML_TYPE_TQP7>(ctx, a, s); break;
#endif
#if defined(STRATA_MMQ_KQUANTS) && defined(STRATA_KQ_DSO)
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q5_1: {
            const int e = kq::run((int) t, &a, s);
            if (e != 0) {
                std::fprintf(stderr, "prefill mmq: the K-quant library failed on type %d (error %d)\n", (int) t, e);
                std::exit(1);
            }
            break;
        }
#elif defined(STRATA_MMQ_KQUANTS)
        case GGML_TYPE_Q4_K: mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_K: mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, a, s); break;
        case GGML_TYPE_Q6_K: mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s); break;
        case GGML_TYPE_Q5_1: mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, a, s); break;
#endif
#if !defined(GGML_USE_HIP)   // NVFP4: CUDA only (no HIP instance, no W4A8 unit)
        case GGML_TYPE_NVFP4:
            if (x2_mode()) {
                if (p.w_cols >= kX2MinK) {
                    run_nvfp4_a44(ctx, a, s);
                } else {   // below kX2MinK the activations are q8_1 (quantize): w4a8, without the FP4 row scale
                    mmq_args a8 = a;
                    a8.y_scale = nullptr;
                    run_nvfp4_w4a8(ctx, a8, s);
                }
            } else if (fp4_activations(t)) run_nvfp4_w4a4(ctx, a, s);
            else run_nvfp4_w4a8(ctx, a, s);
            break;
        case GGML_TYPE_Q4I:
            run_q4i_w4a8(ctx, a, s);
            break;
#endif
        default:
            std::fprintf(stderr, "prefill mmq: type %d is not covered\n", (int) t);
            std::exit(1);
    }
    ck(cudaGetLastError(), "mul_mat_q");
}

// ---- STRATA_MMQ_DIRECT ----
bool tab_built() {
#if defined(STRATA_MMQ_TAB) && !defined(__HIPCC__)
    return true;
#else
    return false;
#endif
}

bool tab_fits(int t, int64_t w_rows) {
    return tab_built() && w_rows % 128 == 0 && tab_has_type(t) && fits(t, w_rows);
}

size_t overread_bytes(int t, int64_t cols) {
    if (!supported(t)) return 0;
    // the K tile's over-read for each (fallback=false) config on any visible GPU, the largest of them: the over-read
    // is not monotonic in the tile length (20 blocks: 12 more with a 16-block tile, 4 with a 24-block one), so each
    // config's own; MMQ_ITER_K's is the floor (it is the tile when no config is known)
    const int64_t qk = type_blck((int) t), bpn = cols / qk;
    auto over = [&](int64_t k_vram) -> int64_t {
        const int64_t bpi = k_vram / qk;
        return bpi > 0 ? (bpi - bpn % bpi) % bpi : 0;
    };
    int64_t blocks = over(MMQ_ITER_K);
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id)
        for (int J = 8; J <= kMmqTileColsMax; J += kMmqTileColsStep) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(cfg_t((int) t), J, false, info.devices[id].cc);
            if (c.type != GGML_TYPE_COUNT) blocks = std::max<int64_t>(blocks, over(c.K_vram));
        }
    return (size_t) blocks * type_bytes((int) t);
}

bool whole_tiles(int t, int64_t w_rows, int n_experts) {
    if (!supported(t) || w_rows % 128 != 0 || n_experts <= 0) return false;
    // launch_mul_mat_q's grid: without stream-k one block per tile; with it one block per tile when the tiles fill
    // their waves to >= 90 % (NVIDIA), else nsm blocks that split tiles along K at boundaries set by the tile count.
    // The tile count is nty * n_experts * ntx, ntx = any positive count of J-wide column tiles (max_rows decides),
    // and ntiles >= 9 * nsm always fills its waves to >= 90 %: the ntx below that are checked one by one.
    const ggml_cuda_device_info& info = ggml_cuda_info();
    for (int id = 0; id < info.device_count; ++id) {
        const int cc = info.devices[id].cc, nsm = info.devices[id].nsm;
        const size_t smpbo = info.devices[id].smpbo;
        bool any = false, stream_k = false;
        ggml_cuda_mmq_config c0 = ggml_cuda_mmq_get_config(cfg_t((int) t), 8, false, cc);
        for (int J = 8; J <= kMmqTileColsMax; J += kMmqTileColsStep) {
            const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(cfg_t((int) t), J, false, cc);
            if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, cc) > smpbo) continue;
            if (!any) c0 = c;
            any = true;
            // every tile width accumulates each output over the same K tiles in the same order
            if (c.I != c0.I || c.K_vram != c0.K_vram || c.sram_layout != c0.sram_layout) return false;
            stream_k = stream_k || c.stream_k;
        }
        if (!any) return false;
        if (!stream_k) continue;
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || nsm <= 0) return false;
        const int64_t per_ntx = (w_rows / c0.I) * n_experts;
        for (int64_t ntx = 1; per_ntx * ntx < 9 * (int64_t) nsm + per_ntx; ++ntx) {
            const int64_t tiles = per_ntx * ntx, waves = (tiles + nsm - 1) / nsm;
            if (100 * tiles / (nsm * waves) < 90) return false;
        }
    }
    return true;
}

bool launch_splits_k(int t, int64_t w_rows, int64_t max_rows, int n_experts) {
    if (!supported(t) || w_rows <= 0 || max_rows <= 0 || n_experts <= 0) return false;
    const ggml_cuda_device_info& info = ggml_cuda_info();
    int id = 0;
    cudaGetDevice(&id);
    if (id < 0 || id >= info.device_count) return true;
    const int cc = info.devices[id].cc, nsm = info.devices[id].nsm;
    const size_t smpbo = info.devices[id].smpbo;
    // mul_mat_q_switch_J: the first tile width (8, 16, ...) with the fewest column tiles that fits the shared memory
    int best_I = 0;
    bool best_stream_k = false;
    int64_t ntiles_best = INT64_MAX;
    for (int J = 8; J <= 128 && ntiles_best > 1; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(cfg_t((int) t), J, false, cc);
        if (c.type == GGML_TYPE_COUNT || mmq_get_nbytes_shared(c, cc) > smpbo) continue;
        const int64_t ntx = (max_rows + c.J - 1) / c.J;
        if (ntx < ntiles_best) { ntiles_best = ntx; best_I = c.I; best_stream_k = c.stream_k; }
    }
    if (ntiles_best == INT64_MAX) return true;   // no tile fits: not a launch to predict
    if (!best_stream_k) return false;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || nsm <= 0) return true;
    // launch_mul_mat_q: one block per tile when the tiles fill >= 90 % of their waves, else nsm blocks and a fixup
    // whenever the tile count is not a multiple of them
    const int64_t nty = (w_rows + best_I - 1) / best_I, ntiles = nty * ntiles_best * n_experts;
    const int64_t waves = (ntiles + nsm - 1) / nsm;
    return 100 * ntiles / (nsm * waves) < 90 && ntiles % nsm != 0;
}

int direct_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_MMQ_DIRECT");
        const int m = v ? std::atoi(v) : 0;
        if (m != 1 && m != 2) return 0;
        if (!tab_built()) {
            std::fprintf(stderr, "strata: STRATA_MMQ_DIRECT=%d is ignored: this build has no pointer-table MMQ "
                                 "(CUDA with STRATA_MMQ_TAB only)\n", m);
            return 0;
        }
        return m;
    }();
    return mode;
}

size_t direct_slot_guard() { return direct_mode() != 0 ? kSlotGuard : 0; }

void prep_group(const GuardTab& g, size_t guard_bytes, void* tail_gu, void* tail_d, size_t tail_bytes, void* stream) {
#if !defined(STRATA_MMQ_TAB) || defined(__HIPCC__)
    // never reached: only a direct group calls it, and direct_mode() is 0 without the pointer-table MMQ
    (void) g; (void) guard_bytes; (void) tail_gu; (void) tail_d; (void) tail_bytes; (void) stream;
    std::fprintf(stderr, "prefill mmq: this build has no pointer-table MMQ (STRATA_MMQ_TAB)\n");
    std::exit(1);
#else
    const int n = g.n > 0 ? std::min(g.n, kGatherGroupMax) : 0;
    const size_t guard = n > 0 ? guard_bytes : 0;
    const size_t tail = tail_gu || tail_d ? tail_bytes : 0;
    if (guard == 0 && tail == 0) return;
    GuardTab gt = g;
    gt.n = guard > 0 ? n : 0;
    const bool tail16 = ((uintptr_t) tail_gu | (uintptr_t) tail_d | tail_bytes) % 16 == 0;
    const size_t span = std::max(guard, tail);
    prep_group_kernel<<<dim3(blocks((int64_t) span), (unsigned) (gt.n + 2)), 256, 0, (cudaStream_t) stream>>>(
        gt, (int64_t) guard, (uint8_t*) tail_gu, (uint8_t*) tail_d, (int64_t) tail, tail16);
    ck(cudaGetLastError(), "prep_group");
#endif
}

// strata-nvfp4: the in-place (pointer-table) and w4a4x2 queries and the fused swiglu_quant (MMQ side)
bool direct_ok(int t) {
#if defined(GGML_USE_HIP)
    (void) t;
    return false;
#else
    // Q8_0, and NVFP4 in w4a4x2 or w4a8 (not w4a4: its unit has no pointer table)
    if (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4I) return true;
    return t == GGML_TYPE_NVFP4 && (x2_mode() || !fp4_activations(t));
#endif
}
bool token_rows_ok(int t, int64_t w_cols) {
#if defined(GGML_USE_HIP)
    (void) t; (void) w_cols;
    return false;
#else
    return t == GGML_TYPE_NVFP4 && x2_mode() && w_cols >= kX2MinK;
#endif
}
bool swiglu_quant_scaled_ok(int t) {
    // the q8_1 D4 rows quantize() writes for a down product's H (K 640): Q8_0, and NVFP4 unless w4a4 takes FP4 rows
    if (t == GGML_TYPE_NVFP4) return fp4_activations(t) ? x2_mode() : true;
    if (t == GGML_TYPE_Q4I) return true;
    return mmq_get_q8_1_ds_layout(cfg_t((int) t)) == MMQ_Q8_1_DS_LAYOUT_D4;
}
bool swiglu_quant_nff_ok(int64_t n_ff) { return n_ff > 0 && n_ff % 32 == 0 && n_ff <= 2048; }
void swiglu_quant(const float* gu, void* hq, int64_t rows, const int32_t* bounds, int n, const float* const* tails,
                  int64_t row0, float* sd, void* stream, int64_t n_ff) {
    if (rows <= 0 || n <= 0) return;
    if (!swiglu_quant_nff_ok(n_ff)) { std::fprintf(stderr, "prefill mmq: swiglu_quant at n_ff %lld\n", (long long) n_ff); std::exit(1); }
    if (n > kGatherGroupMax) { std::fprintf(stderr, "prefill mmq: swiglu_quant over %d experts\n", n); std::exit(1); }
    TailPtrs tp{};
    for (int q = 0; q < n; ++q) tp.p[q] = tails[q];
    swiglu_quant_kernel<<<dim3((unsigned) rows, (unsigned) (pad512(n_ff) / 512)), 128, 0, (cudaStream_t) stream>>>(
        gu, (block_q8_1_mmq*) hq, rows, bounds, n, tp, row0, sd, n_ff);
    ck(cudaGetLastError(), "swiglu_quant");
}

// qwen4-q4i: a dense Q4I projection on the experts' int8 MMQ (Q4I's W4A8 instance), the products the decode path's int8
// dense GEMV already runs at: X (FP16 rows) as q8_1 D4 blocks (quantize_mmq_q8_1's arithmetic, from FP16), the matrix read
// where it lies as ONE "expert" of T rows, then the matrix's global per output column.
__global__ void __launch_bounds__(128) q8_1_from_f16_kernel(const __half* __restrict__ x, int64_t ldx, int64_t cols,
                                                            block_q8_1_mmq* __restrict__ y, int64_t rows) {
    const int64_t ne0 = (cols + 511) / 512 * 512;
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;
    const int64_t r = blockIdx.x;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < cols) {
        const __half2* h = reinterpret_cast<const __half2*>(x + r * ldx + i0);
        const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
        xi = make_float4(a.x, a.y, b.x, b.y);
    }
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
    for (int offset = 32 / 8; offset > 0; offset >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    const float d_inv = 127.0f / amax;
    char4 c;
    c.x = roundf(xi.x * d_inv);
    c.y = roundf(xi.y * d_inv);
    c.z = roundf(xi.z * d_inv);
    c.w = roundf(xi.w * d_inv);
    const float d = 1.0f / d_inv;
    const int64_t k_block = i0 / QK8_1_MMQ, iqs = i0 % QK8_1_MMQ;
    block_q8_1_mmq* yb = y + k_block * rows + r;
    reinterpret_cast<char4*>(yb->qs)[iqs / 4] = c;
    if (iqs % 32 == 0) yb->d4[iqs / 32] = d;
}
__global__ void dense_bounds_kernel(int32_t* b, int32_t rows) { b[0] = 0; b[1] = rows; }
__global__ void dense_col_scale_kernel(float* __restrict__ y, int64_t ldy, int64_t n, int64_t rows, const float* __restrict__ sc, int ns) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    const int64_t r = i / n, c = i - r * n;
    y[r * ldy + c] *= sc[ns == 1 ? 0 : c];
}

bool dense_q4i(const uint16_t* x, int64_t ldx, const void* w, const float* scale, int ns, float* y, int64_t ldy, int64_t rows,
               int64_t n_out, int64_t k, void* stream) {
#if defined(GGML_USE_HIP)
    (void) x; (void) ldx; (void) w; (void) scale; (void) ns; (void) y; (void) ldy; (void) rows; (void) n_out; (void) k; (void) stream;
    return false;
#else
    if (rows <= 0 || n_out <= 0 || k % 64 != 0 || k % 4 != 0 || (ldx > 0 && ldx % 4 != 0)) return false;
    if (((uintptr_t) x & 7) != 0) return false;
    static Context* ctx = nullptr;
    static void* xq = nullptr;
    static size_t xq_cap = 0;
    static int32_t* ids = nullptr;
    static int64_t ids_cap = 0;
    static int32_t* bounds = nullptr;
    if (ctx == nullptr) ctx = new Context();
    const size_t need = q8_bytes(rows, k);
    if (need > xq_cap) {
        if (xq) cudaFree(xq);
        xq = nullptr;
        xq_cap = 0;
        if (cudaMalloc(&xq, need) != cudaSuccess) { cudaGetLastError(); return false; }
        xq_cap = need;
    }
    if (rows > ids_cap) {
        if (ids) cudaFree(ids);
        ids = nullptr;
        ids_cap = 0;
        const int64_t cap = std::max<int64_t>(rows, 16384);
        if (cudaMalloc((void**) &ids, (size_t) cap * 4) != cudaSuccess) { cudaGetLastError(); return false; }
        iota(ids, cap, stream);
        ids_cap = cap;
    }
    if (bounds == nullptr && cudaMalloc((void**) &bounds, 2 * sizeof(int32_t)) != cudaSuccess) { cudaGetLastError(); bounds = nullptr; return false; }
    const cudaStream_t st = (cudaStream_t) stream;
    q8_1_from_f16_kernel<<<dim3((unsigned) rows, (unsigned) (pad512(k) / 512)), 128, 0, st>>>(
        (const __half*) x, ldx > 0 ? ldx : k, k, (block_q8_1_mmq*) xq, rows);
    dense_bounds_kernel<<<1, 1, 0, st>>>(bounds, (int32_t) rows);
    Product p;
    const void* wp[1] = {w};
    p.w = w; p.type = GGML_TYPE_Q4I; p.w_rows = n_out; p.w_cols = k;
    p.expert_bytes = matrix_bytes(GGML_TYPE_Q4I, n_out, k);
    p.n = 1; p.xq = xq; p.bounds = bounds; p.ids = ids; p.total_rows = rows; p.max_rows = rows;
    p.dst = y; p.ld_dst = ldy > 0 ? ldy : n_out; p.w_ptrs = wp;
    ctx->run(p, stream);
    if (scale != nullptr) {
        const int64_t tot = rows * n_out;
        dense_col_scale_kernel<<<(unsigned) ((tot + 255) / 256), 256, 0, st>>>(y, ldy > 0 ? ldy : n_out, n_out, rows, scale, ns);
    }
    ck(cudaGetLastError(), "dense_q4i");
    return true;
#endif
}

// strata-nvfp4 (pfx): the grouped FP4 GEMM (mmq_nvfp4_fp4g.cu, the 12xa unit)
#if !defined(GGML_USE_HIP)
}  // namespace strata::prefill::mmq
namespace strata::prefill::fp4g {
bool available();
int run_group(int n, const void* const* gu, const void* const* dn, const float* const* tail, const int32_t* bounds_gu,
              const int32_t* bounds_d, int64_t r0, int64_t nr, int64_t max_rows, const void* xq, const float* xscale,
              const int32_t* yrows, int64_t x_rows, float* h, void* hq, float* hscale, float* sd, float* dm, int mode,
              void* stream);
void set_dm16(bool on);
}  // namespace strata::prefill::fp4g
namespace strata::prefill::mmq {
#endif
int fp4g_mode() {
#if defined(GGML_USE_HIP)
    return 0;
#else
    static const int m = [] {
        // strata-nvfp4 (owner 2026-11-19): mode 2 by default where the 12x unit runs (NOTES-pfx.md, NOTES-int.md:
        // 16K -5%, 64K -4.6%, first-token KL vs fp16 not worse than MMQ); STRATA_PF_FP4G=0 is the way back to MMQ
        const char* v = std::getenv("STRATA_PF_FP4G");
        const int want = v && v[0] ? std::atoi(v) : 2;
        if (want != 1 && want != 2) return 0;
        if (strata::emulated_cc() || !fp4g::available()) {
            if (v && v[0]) std::fprintf(stderr, "strata: STRATA_PF_FP4G=%d needs an sm_12x card in a 12x build: MMQ\n", want);
            return 0;
        }
        std::fprintf(stderr, "strata: prompt NVFP4 experts on the grouped FP4 kernel (STRATA_PF_FP4G=%d: gate/up two FP4 terms%s)\n",
                     want, want == 2 ? ", down two FP4 terms" : ", down MMQ w4a8");
        return want;
    }();
    return m;
#endif
}
int fp4g_group(int n, const void* const* gu, const void* const* dn, const float* const* tail, const int32_t* bounds_gu,
               const int32_t* bounds_d, int64_t r0, int64_t nr, int64_t max_rows, const void* xq, const float* xscale,
               const int32_t* yrows, int64_t x_rows, float* h, void* hq, float* hscale, float* sd, float* dm,
               void* stream) {
#if defined(GGML_USE_HIP)
    (void) n; (void) gu; (void) dn; (void) tail; (void) bounds_gu; (void) bounds_d; (void) r0; (void) nr; (void) max_rows;
    (void) xq; (void) xscale; (void) yrows; (void) x_rows; (void) h; (void) hq; (void) hscale; (void) sd; (void) dm; (void) stream;
    return 0;
#else
    const int mode = fp4g_mode();
    if (mode == 0 || !x2_mode()) return 0;
    return fp4g::run_group(n, gu, dn, tail, bounds_gu, bounds_d, r0, nr, max_rows, xq, xscale, yrows, x_rows, h, hq,
                           hscale, sd, dm, mode, stream);
#endif
}
void fp4g_set_dm16(bool on) {
#if defined(GGML_USE_HIP)
    (void) on;
#else
    fp4g::set_dm16(on);
#endif
}

bool swiglu_quant_ok(int t) {
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // the q8_1 D4 rows quantize() writes for a down product's H (K 640)
    return supported(t) && !fp4_activations(t) && mmq_get_q8_1_ds_layout(cfg_t((int) t)) == MMQ_Q8_1_DS_LAYOUT_D4;
#else
    (void) t;
    return false;   // HIP: not checked against the HIP build's quantizer; outside the SM60 build: not built
#endif
}

void swiglu_quant(const float* gu, void* hq, int64_t rows, bool interleaved, void* stream) {
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    if (rows <= 0) return;
    const dim3 grid((unsigned) rows, 2);
    if (interleaved) swiglu_quant_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(gu, (block_q8_1_mmq*) hq, rows);
    else swiglu_quant_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(gu, (block_q8_1_mmq*) hq, rows);
    ck(cudaGetLastError(), "swiglu_quant");
#else
    (void) gu; (void) hq; (void) rows; (void) interleaved; (void) stream;
#endif
}

#if defined(__HIPCC__)
void f16_to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<blocks(n), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    ck(cudaGetLastError(), "f16_to_f32");
}

void set_bounds(int32_t* dst, int32_t rows, void* stream) {
    set_bounds_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(dst, rows);
    ck(cudaGetLastError(), "set_bounds");
}
#endif

}  // namespace strata::prefill::mmq
