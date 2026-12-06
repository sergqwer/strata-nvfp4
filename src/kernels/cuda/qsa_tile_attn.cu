// src/kernels/cuda/qsa_tile_attn.cu - see include/strata/kernels/qsa_tile_attn.hpp.
#include "strata/kernels/qsa_tile_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
#include <algorithm>

namespace strata::kernels {
namespace {

constexpr int HD = 256;
constexpr int G = (int) (strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv);
constexpr bool kTileGeom = G >= 8 && G <= 16 && 16 % G == 0 && strata::core::kCompiledGeometry.head_dim == HD;
constexpr int GG = kTileGeom ? G : 8;   // (the kernel is compiled for 8 on a geometry the host never launches it for)
constexpr int QW = 16 / GG;             // queries per warp (16 rows)
constexpr int NW = 4;                   // warps
constexpr int TQ = NW * QW;             // queries per block (8 at G = 8): mask bits 4 * TQ <= 32
constexpr int CH = 32;                  // cells per chunk
constexpr int CB = CH / 4;              // 4-cell blocks per chunk
constexpr int WB = 8192;                // a window's 4-cell blocks (bitmap of 1 KB)
constexpr int CAP = 1024;               // union entries a window holds (a window with more is cut at its CAP-th block)
static_assert(4 * TQ <= 32, "qsa_tile_attn: the per-block mask holds 4 cells x TQ queries in 32 bits");

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_TA_SM80 1
#else
#define STRATA_TA_SM80 0
#endif

template <int TQN, typename MT>
struct USmemT {                 // the window's union (TQN queries, MT: a 4-cell block's mask, 4 * TQN bits)
    uint32_t bitmap[WB / 32];
    int ublk[CAP];
    MT umask[CAP];              // bit 4 * query + cell % 4
    int ptr[TQN], nq[TQN], e1[TQN], e2[TQN];
    int B0, Bend, U, done;
};
using USmem = USmemT<TQ, uint32_t>;
struct TSmemI8 {                // int8 KV: raw codes land, then become FP16 codes (K row-major, V transposed)
    int8_t rk[CH][HD];          // raw K codes, 16-byte pieces XOR-swizzled by the cell
    int8_t rv[CH][HD];
    uint16_t rks[CH][4];        // raw FP16 scales per 64 dims
    uint16_t rvs[CH][4];
    __half kh[CH][HD + 8];      // K codes as FP16 [cell][dim]
    __half vt[HD][CH + 8];      // V codes as FP16, transposed [dim][cell]
    float ks[CH][4];            // K / V scales (0 for a cell no query of the tile reads)
    float vs[CH][4];
    uint32_t cm[CB];            // the chunk's blocks' masks
    USmem u;
};
// p as hi + lo FP16 halves (two MMAs a product, as qsa_prompt_attn), prescaled by 2^14 so the lo halves stay out of FP16's
// subnormals; q prescaled by a power of two per row (its largest value near 2^14).  STRATA_QSA_TILE_QLO=1 at build time
// adds q's lo halves too (FP32-level scores, as qsa_prompt_attn), parked in the block's own output rows until the rows
// are written: 64K attn 610 -> 1420 ms, so off.  Single FP16 p (PLO=0): kl_first geode 0.151 -> 0.236.
#ifndef STRATA_QSA_TILE_QLO
#define STRATA_QSA_TILE_QLO 0
#endif
#ifndef STRATA_QSA_TILE_PLO
#define STRATA_QSA_TILE_PLO 1
#endif
constexpr float PSC = 16384.0f;
__device__ uint32_t g_qlo_zero[128];   // the lo words of a padding row past n_q (read, never written)
#ifndef STRATA_QSA_TILE_STAGES
#define STRATA_QSA_TILE_STAGES 1
#endif
constexpr int NST = STRATA_QSA_TILE_STAGES;   // FP16 KV stages: 1 (default: 38 KB, two blocks an SM, 64K prompt attn 864 -> 519 ms) or 2 (one block an SM, the next chunk lands while one computes)
struct TSmemF16 {               // FP16 KV: NST stages of K and V rows as stored
    __half kh[NST][CH][HD + 8];
    __half vh[NST][CH][HD + 8];
    USmem u;
};

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if STRATA_TA_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
    __trap();
#endif
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool valid) {
#if STRATA_TA_SM80
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    (void) smem; (void) gmem; (void) valid;
    __trap();
#endif
}
__device__ __forceinline__ void cp8(void* smem, const void* gmem, bool valid) {
#if STRATA_TA_SM80
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
#else
    (void) smem; (void) gmem; (void) valid;
#endif
}
__device__ __forceinline__ void cp_commit() {
#if STRATA_TA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_wait_all() {
#if STRATA_TA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
__device__ __forceinline__ uint32_t h2u(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ int lower_bound_i(const int32_t* __restrict__ L, int lo, int hi, int v) {
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (__ldg(L + m) < v) lo = m + 1; else hi = m;
    }
    return lo;
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, const void* smem) {
#if STRATA_TA_SM80
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa));
#else
    (void) smem;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}
__device__ __forceinline__ void cp_wait1() {
#if STRATA_TA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

// The next window of the tile's selections into u: [B0, Bend) in 4-cell blocks, at most CAP of them in the union (a window
// with more is cut after its CAP-th block); returns false when every query's list is used up.
template <int NTH = 128, int TQN = TQ, typename MT = uint32_t>
__device__ bool next_window(USmemT<TQN, MT>& u, const int32_t* __restrict__ ids, int q0, int cap, int t, int lane, int warp) {
    if (t < TQN) u.e1[t] = u.ptr[t] < u.nq[t] ? __ldg(ids + (size_t) (q0 + t) * cap + u.ptr[t]) : INT_MAX;
    __syncthreads();
    if (t == 0) {
        int mn = INT_MAX;
#pragma unroll
        for (int j = 0; j < TQN; ++j) mn = min(mn, u.e1[j]);
        u.done = mn == INT_MAX;
        u.B0 = mn == INT_MAX ? 0 : mn >> 2;
    }
    __syncthreads();
    if (u.done) return false;
    const int B0 = u.B0;
    if (t < TQN) u.e1[t] = lower_bound_i(ids + (size_t) (q0 + t) * cap, u.ptr[t], u.nq[t], (B0 + WB) * 4);
    for (int i = t; i < WB / 32; i += NTH) u.bitmap[i] = 0u;
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < TQN; ++j) {
        const int32_t* L = ids + (size_t) (q0 + j) * cap;
        for (int i = u.ptr[j] + t; i < u.e1[j]; i += NTH) {
            const int b = (__ldg(L + i) >> 2) - B0;
            atomicOr(&u.bitmap[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();
    if (warp == 0) {   // compaction: 256 words, 8 a lane, in block order
        uint32_t w[8];
        int cnt = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) { w[k] = u.bitmap[lane * 8 + k]; cnt += __popc(w[k]); }
        int incl = cnt;
#pragma unroll
        for (int o2 = 1; o2 < 32; o2 <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, incl, o2);
            if (lane >= o2) incl += v;
        }
        const int total = __shfl_sync(0xffffffffu, incl, 31);
        int base = incl - cnt;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t x = w[k];
            while (x != 0u && base < CAP) {
                const int bit = __ffs(x) - 1;
                x &= x - 1u;
                u.ublk[base++] = B0 + (lane * 8 + k) * 32 + bit;
            }
        }
        if (lane == 0) { u.U = total < CAP ? total : CAP; u.done = total > CAP; }
    }
    __syncthreads();
    if (t == 0) u.Bend = u.done ? u.ublk[CAP - 1] + 1 : B0 + WB;
    __syncthreads();
    const int U = u.U, Bend = u.Bend;
    if (t < TQN) u.e2[t] = Bend == B0 + WB ? u.e1[t] : lower_bound_i(ids + (size_t) (q0 + t) * cap, u.ptr[t], u.e1[t], Bend * 4);
    for (int i = t; i < U; i += NTH) u.umask[i] = (MT) 0;
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < TQN; ++j) {
        const int32_t* L = ids + (size_t) (q0 + j) * cap;
        for (int i = u.ptr[j] + t; i < u.e2[j]; i += NTH) {
            const int cell = __ldg(L + i), b = cell >> 2;
            int lo = 0, hi = U;
            while (lo < hi) {
                const int m = (lo + hi) >> 1;
                if (u.ublk[m] < b) lo = m + 1; else hi = m;
            }
            atomicOr(&u.umask[lo], (MT) 1 << (4 * j + (cell & 3)));
        }
    }
    __syncthreads();
    if (t < TQN) u.ptr[t] = u.e2[t];
    if (t == 0) u.done = 0;
    return true;
}

// One chunk of CH cells for this warp's 16 rows: q.k (+ the K scale per 64 dims where `ksc`), the mask, the online softmax,
// p.v (p times the V scale per 64 dims where `vsc`).  K: kh[cell][dim] FP16.  V: VT ? vt[dim][cell] : vh[cell][dim] (ldmatrix.trans).
template <bool VT>
__device__ __forceinline__ void chunk_math(const uint32_t (&qa)[16][4], float (&o)[32][4], float (&mr)[2], float (&lr)[2],
                                           const __half (*kh)[HD + 8], const __half* vbase, const float (*ksc)[4],
                                           const float (*vsc)[4], const uint32_t* cm, int j0, int j1, int lane,
                                           const uint32_t* __restrict__ ql0, const uint32_t* __restrict__ ql1, float qd0, float qd1) {
    const int gid = lane >> 2, tig = lane & 3;
    float s[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        float a[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) a[nt][0] = a[nt][1] = a[nt][2] = a[nt][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ks = g * 4 + kk;
#if STRATA_QSA_TILE_QLO
            // the lo halves of rows gid / gid + 8 at dims ks*16 + 2 tig (+8): words 2 ks, 2 ks + 1 of this thread's
            const uint32_t qlo[4] = {ql0[2 * ks], ql1[2 * ks], ql0[2 * ks + 1], ql1[2 * ks + 1]};
#endif
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const __half* kr = &kh[nt * 8 + gid][ks * 16 + 2 * tig];
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr), b1 = *reinterpret_cast<const uint32_t*>(kr + 8);
                mma16816(a[nt], qa[ks], b0, b1);
#if STRATA_QSA_TILE_QLO
                mma16816(a[nt], qlo, b0, b1);
#endif
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cl = nt * 8 + 2 * tig;
            const float sa = ksc ? ksc[cl][g] : 1.0f, sb = ksc ? ksc[cl + 1][g] : 1.0f;
            s[nt][0] += a[nt][0] * sa;
            s[nt][1] += a[nt][1] * sb;
            s[nt][2] += a[nt][2] * sa;
            s[nt][3] += a[nt][3] * sb;
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) { s[nt][0] *= qd0; s[nt][1] *= qd0; s[nt][2] *= qd1; s[nt][3] *= qd1; }
    float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int cl = nt * 8 + 2 * tig + (e & 1), j = e < 2 ? j0 : j1;
            if (((cm[cl >> 2] >> (4 * j + (cl & 3))) & 1u) == 0u) s[nt][e] = -INFINITY;
            mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
        }
    float alpha[2];
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 1));
        mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], 2));
        const float mn = fmaxf(mr[rh], mx[rh]);
        alpha[rh] = mn == -INFINITY ? 1.0f : exp2f(mr[rh] - mn);
        mr[rh] = mn;
    }
    float ps[2] = {0.0f, 0.0f};
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float m = mr[e >> 1];
            const float pv = m == -INFINITY ? 0.0f : exp2f(s[nt][e] - m);
            s[nt][e] = pv;
            ps[e >> 1] += pv;
        }
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) lr[rh] = lr[rh] * alpha[rh] + ps[rh];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        o[i][0] *= alpha[0]; o[i][1] *= alpha[0];
        o[i][2] *= alpha[1]; o[i][3] *= alpha[1];
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t pa[2][4];
#if STRATA_QSA_TILE_PLO
        uint32_t pl[2][4];
#endif
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int c0 = kk * 16 + 2 * tig;
            const float w0 = (vsc ? vsc[c0][g] : 1.0f) * PSC, w1 = (vsc ? vsc[c0 + 1][g] : 1.0f) * PSC;
            const float w8 = (vsc ? vsc[c0 + 8][g] : 1.0f) * PSC, w9 = (vsc ? vsc[c0 + 9][g] : 1.0f) * PSC;
            const float pv[4][2] = {{s[2 * kk][0] * w0, s[2 * kk][1] * w1}, {s[2 * kk][2] * w0, s[2 * kk][3] * w1},
                                    {s[2 * kk + 1][0] * w8, s[2 * kk + 1][1] * w9}, {s[2 * kk + 1][2] * w8, s[2 * kk + 1][3] * w9}};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const __half2 h = __floats2half2_rn(pv[r][0], pv[r][1]);
                pa[kk][r] = *reinterpret_cast<const uint32_t*>(&h);
#if STRATA_QSA_TILE_PLO
                const float2 f = __half22float2(h);
                pl[kk][r] = h2u(pv[r][0] - f.x, pv[r][1] - f.y);
#endif
            }
        }
        if constexpr (VT) {
            const __half (*vt)[CH + 8] = reinterpret_cast<const __half (*)[CH + 8]>(vbase);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = g * 64 + nt * 8 + gid;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const __half* vr = &vt[d][kk * 16 + 2 * tig];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr), b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
                    mma16816(o[g * 8 + nt], pa[kk], b0, b1);
#if STRATA_QSA_TILE_PLO
                    mma16816(o[g * 8 + nt], pl[kk], b0, b1);
#endif
                }
            }
        } else {
            const __half (*vh)[HD + 8] = reinterpret_cast<const __half (*)[HD + 8]>(vbase);
            // ldmatrix.trans x4: cells kk*16 + (lane & 15), dims n0 + 8 * (lane >> 4): b0 / b1 of n-tiles n0 and n0 + 8
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                const int n0 = g * 64 + np * 16;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t r[4];
                    ldsm_x4_t(r, &vh[kk * 16 + (lane & 15)][n0 + 8 * (lane >> 4)]);
                    mma16816(o[g * 8 + 2 * np], pa[kk], r[0], r[1]);
                    mma16816(o[g * 8 + 2 * np + 1], pa[kk], r[2], r[3]);
#if STRATA_QSA_TILE_PLO
                    mma16816(o[g * 8 + 2 * np], pl[kk], r[0], r[1]);
                    mma16816(o[g * 8 + 2 * np + 1], pl[kk], r[2], r[3]);
#endif
                }
            }
        }
    }
}

template <bool I8>
__global__ void __launch_bounds__(128, (I8 || NST == 2) ? 1 : 2) tile_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                           const int32_t* __restrict__ ids,
                                                           const int32_t* __restrict__ steps, int n_q, int n_kv,
                                                           int page_size, float scale_log2, float* __restrict__ attn,
                                                           int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    using Sm = typename std::conditional<I8, TSmemI8, TSmemF16>::type;
    Sm& S = *reinterpret_cast<Sm*>(smem_raw);
    USmem& u = S.u;
    const int q0 = blockIdx.x * TQ, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int n_head = n_kv * GG;
    const int j0 = warp * QW + gid / GG, h0 = gid % GG, j1 = warp * QW + (gid + 8) / GG, h1 = (gid + 8) % GG;
    const bool v0 = q0 + j0 < n_q, v1 = q0 + j1 < n_q;

    // q as the A fragments of 16 k-steps: each row times a power of two (its largest value near 2^14), split into hi
    // (registers) and lo halves (this thread's words of its own output rows); the scores take log2(e) / sqrt(d) and the
    // power back out (qd)
    uint32_t qa[16][4];
    float qd0, qd1;
    // this thread's 32 words of row j0/h0 and of row j1/h1 in the output rows (the block's own: nothing else reads them)
    uint32_t* const ql0 = (v0 ? reinterpret_cast<uint32_t*>(attn + ((size_t) (q0 + j0) * n_head + (size_t) kvh * GG + h0) * HD)
                              : g_qlo_zero) + 32 * tig;
    uint32_t* const ql1 = (v1 ? reinterpret_cast<uint32_t*>(attn + ((size_t) (q0 + j1) * n_head + (size_t) kvh * GG + h1) * HD)
                              : g_qlo_zero) + 32 * tig;
    {
        const float* qr0 = q + ((size_t) (q0 + j0) * n_head + (size_t) kvh * GG + h0) * HD;
        const float* qr1 = q + ((size_t) (q0 + j1) * n_head + (size_t) kvh * GG + h1) * HD;
        float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int d = ks * 16 + 2 * tig;
            if (v0) {
                const float2 a = *reinterpret_cast<const float2*>(qr0 + d), c = *reinterpret_cast<const float2*>(qr0 + d + 8);
                m0 = fmaxf(m0, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(c.x), fabsf(c.y))));
            }
            if (v1) {
                const float2 b = *reinterpret_cast<const float2*>(qr1 + d), e = *reinterpret_cast<const float2*>(qr1 + d + 8);
                m1 = fmaxf(m1, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(e.x), fabsf(e.y))));
            }
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        int e0 = 0, e1 = 0;
        if (m0 > 0.0f) frexpf(m0, &e0);   // m0 < 2^e0
        if (m1 > 0.0f) frexpf(m1, &e1);
        const float u0 = ldexpf(1.0f, 14 - e0), u1 = ldexpf(1.0f, 14 - e1);
        qd0 = ldexpf(scale_log2, e0 - 14);
        qd1 = ldexpf(scale_log2, e1 - 14);
        auto split = [](float x, float y, uint32_t& hi, uint32_t& lo) {
            const __half2 h = __floats2half2_rn(x, y);
            const float2 f = __half22float2(h);
            hi = *reinterpret_cast<const uint32_t*>(&h);
            lo = h2u(x - f.x, y - f.y);
        };
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const int d = ks * 16 + 2 * tig;
            const float2 a = v0 ? *reinterpret_cast<const float2*>(qr0 + d) : make_float2(0.f, 0.f);
            const float2 b = v1 ? *reinterpret_cast<const float2*>(qr1 + d) : make_float2(0.f, 0.f);
            const float2 c = v0 ? *reinterpret_cast<const float2*>(qr0 + d + 8) : make_float2(0.f, 0.f);
            const float2 e = v1 ? *reinterpret_cast<const float2*>(qr1 + d + 8) : make_float2(0.f, 0.f);
            uint32_t la, lb, lc, le;
            split(a.x * u0, a.y * u0, qa[ks][0], la);
            split(b.x * u1, b.y * u1, qa[ks][1], lb);
            split(c.x * u0, c.y * u0, qa[ks][2], lc);
            split(e.x * u1, e.y * u1, qa[ks][3], le);
#if STRATA_QSA_TILE_QLO
            if (v0) { ql0[2 * ks] = la; ql0[2 * ks + 1] = lc; }
            if (v1) { ql1[2 * ks] = lb; ql1[2 * ks + 1] = le; }
#endif
        }
    }
    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mr[2] = {-INFINITY, -INFINITY}, lr[2] = {0.0f, 0.0f};

    if (t < TQ) {
        u.ptr[t] = 0;
        u.nq[t] = q0 + t < n_q ? __ldg(steps + (size_t) (q0 + t) * kStepCount + kStepWidth) : 0;
    }
    __syncthreads();

    // a chunk cell's pool row, or -1 (a cell no query of the tile reads, or past the union: zero-filled)
    auto row_of = [&](int c, int cc) -> long long {
        const int blk = c * CB + (cc >> 2);
        if (blk >= u.U || (u.umask[blk] & (0x11111111u << (cc & 3))) == 0u) return -1;
        const int cell = u.ublk[blk] * 4 + (cc & 3);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv + kvh) * page_size + cell % page_size;
    };
    // one chunk's rows: int8 into the raw buffers (+ scales), FP16 straight into stage `st`
    auto issue = [&](int c, int st) {
        if constexpr (I8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int idx = t + 128 * i, kv = idx >> 9, cc = (idx >> 4) & 31, pc = idx & 15;
                const long long r = row_of(c, cc);
                const size_t off = r >= 0 ? (size_t) r * HD + pc * 16 : 0;
                int8_t* dst = (kv == 0 ? &S.rk[cc][0] : &S.rv[cc][0]) + ((pc ^ (cc & 15)) << 4);
                cp16(dst, (kv == 0 ? p.k_q : p.v_q) + off, r >= 0);
            }
            if (t < 64) {
                const int kv = t >> 5, cc = t & 31;
                const long long r = row_of(c, cc);
                const size_t off = r >= 0 ? (size_t) r * (HD / KV_Q8_GROUP) : 0;
                cp8(kv == 0 ? &S.rks[cc][0] : &S.rvs[cc][0], (kv == 0 ? p.k_scale : p.v_scale) + off, r >= 0);
            }
            (void) st;
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) {   // 32 cells x 32 pieces x 2
                const int idx = t + 128 * i, kv = idx >> 10, cc = (idx >> 5) & 31, pc = idx & 31;
                const long long r = row_of(c, cc);
                const size_t off = r >= 0 ? (size_t) r * HD + pc * 8 : 0;
                __half* dst = kv == 0 ? &S.kh[st][cc][pc * 8] : &S.vh[st][cc][pc * 8];
                cp16(dst, (kv == 0 ? p.k_pool : p.v_pool) + off, r >= 0);
            }
        }
        cp_commit();
    };

    while (next_window(u, ids, q0, cap, t, lane, warp)) {
        const int U = u.U;
        const int nch = (U + CB - 1) / CB;
        issue(0, 0);
        for (int c = 0; c < nch; ++c) {
            if constexpr (I8) {
                cp_wait_all();
                __syncthreads();
                // raw -> FP16 codes (K row-major, V transposed), the scales and the chunk masks
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = t + 128 * i, cc = idx >> 4, pc = idx & 15;
                    const int4 r = *reinterpret_cast<const int4*>(&S.rk[cc][(pc ^ (cc & 15)) << 4]);
                    const int rr[4] = {r.x, r.y, r.z, r.w};
                    uint32_t hw[8];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int x = rr[k];
                        hw[2 * k] = h2u((float) (int8_t) (x & 0xff), (float) (int8_t) ((x >> 8) & 0xff));
                        hw[2 * k + 1] = h2u((float) (int8_t) ((x >> 16) & 0xff), (float) (int8_t) ((x >> 24) & 0xff));
                    }
                    uint4* dk = reinterpret_cast<uint4*>(&S.kh[cc][pc * 16]);
                    dk[0] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                    dk[1] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
                }
#pragma unroll 4
                for (int i = 0; i < 16; ++i) {   // lane = cell, warp w: dim quads w * 16 .. + 15
                    const int qd = warp * 16 + i;
                    const int x = *reinterpret_cast<const int*>(&S.rv[lane][(((qd >> 2) ^ (lane & 15)) << 4) + (qd & 3) * 4]);
                    S.vt[qd * 4 + 0][lane] = __float2half_rn((float) (int8_t) (x & 0xff));
                    S.vt[qd * 4 + 1][lane] = __float2half_rn((float) (int8_t) ((x >> 8) & 0xff));
                    S.vt[qd * 4 + 2][lane] = __float2half_rn((float) (int8_t) ((x >> 16) & 0xff));
                    S.vt[qd * 4 + 3][lane] = __float2half_rn((float) (int8_t) ((x >> 24) & 0xff));
                }
                if (t < 32) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) S.ks[t][g] = __half2float(__ushort_as_half(S.rks[t][g]));
                } else if (t < 64) {
#pragma unroll
                    for (int g = 0; g < 4; ++g) S.vs[t - 32][g] = __half2float(__ushort_as_half(S.rvs[t - 32][g]));
                } else if (t < 64 + CB) {
                    const int blk = c * CB + (t - 64);
                    S.cm[t - 64] = blk < U ? u.umask[blk] : 0u;
                }
                __syncthreads();
                if (c + 1 < nch) issue(c + 1, 0);
                chunk_math<true>(qa, o, mr, lr, S.kh, &S.vt[0][0], S.ks, S.vs, S.cm, j0, j1, lane, ql0, ql1, qd0, qd1);
            } else {
                if constexpr (NST == 1) {
                    if (c > 0) issue(c, 0);   // (chunk 0 was issued above)
                    cp_wait_all();
                } else if (c + 1 < nch) { issue(c + 1, (c + 1) & 1); cp_wait1(); } else cp_wait_all();
                __syncthreads();
                // (the union's masks of chunk c: blocks c * CB .. + 7, past U the issue zero-filled and the mask is read as 0)
                uint32_t cm[CB];
#pragma unroll
                for (int k = 0; k < CB; ++k) cm[k] = c * CB + k < U ? u.umask[c * CB + k] : 0u;
                chunk_math<false>(qa, o, mr, lr, S.kh[c % NST], &S.vh[c % NST][0][0], nullptr, nullptr, cm, j0, j1, lane, ql0, ql1, qd0, qd1);
                __syncthreads();   // stage c & 1 is free for chunk c + 2
            }
        }
        __syncthreads();
    }

    // ---- 1 / l and the rows out
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        float l = lr[rh];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const float inv = l > 0.0f ? 1.0f / (l * PSC) : 0.0f;   // (p went in times 2^14)
        const int j = rh ? j1 : j0, h = rh ? h1 : h0;
        if (q0 + j >= n_q) continue;
        float* out = attn + ((size_t) (q0 + j) * n_head + (size_t) kvh * GG + h) * HD;
#pragma unroll
        for (int nt = 0; nt < 32; ++nt)
            *reinterpret_cast<float2*>(out + nt * 8 + 2 * tig) = make_float2(o[nt][2 * rh] * inv, o[nt][2 * rh + 1] * inv);
    }
}

#include "qsa_tile_attn_i8m.inc"

// STRATA_QSA_TILE_I8M: 1 (default) the int8 K/V tile on int8 tensor cores (qsa_tile_attn_i8m.inc), 0 the FP16-MMA kernel;
// STRATA_QSA_I8M_PP: p's byte planes, 3 (24-bit, default) or 2 (16-bit)
int i8m_mode() {
    static const int m = [] {
        const char* v = std::getenv("STRATA_QSA_TILE_I8M");
        return v == nullptr || v[0] == '\0' ? 1 : std::atoi(v);
    }();
    return m;
}
int i8m_planes() {
    static const int pp = [] {
        const char* v = std::getenv("STRATA_QSA_I8M_PP");
        return v != nullptr && std::atoi(v) == 2 ? 2 : 3;
    }();
    return pp;
}
// STRATA_QSA_I8M_TQ: queries a block, 8 (default: 4 warps, 2 blocks an SM) or 16 (8 warps, one block an SM: the union
// read per query falls 41.6% -> 31.5% of the selections at 49K, but 64K attn 680 -> 872 ms)
int i8m_tq() {
    static const int tq = [] {
        const char* v = std::getenv("STRATA_QSA_I8M_TQ");
        return v != nullptr && std::atoi(v) == 16 ? 16 : 8;
    }();
    return tq;
}
template <int PP, int TQN>
bool launch_i8m(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, int dev) {
    static bool attr[64] = {}, bad[64] = {};
    const int bytes = (int) sizeof(TSmemI8M<TQN>);
    if (bad[dev]) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(tile_attn_i8m_kernel<PP, TQN>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            bad[dev] = true;
            return false;
        }
        attr[dev] = true;
        if (static bool said = false; !said) {
            said = true;
            std::fprintf(stderr, "strata prefill: QSA attention over each %d-query tile's union of selected cells (int8 KV on int8 "
                                 "tensor cores, q 16-bit, p %d-bit fixed point, %d B of shared memory a block; "
                                 "STRATA_QSA_TILE_I8M=0: the FP16-MMA tile)\n", TQN, 8 * PP, bytes);
        }
    }
    if (static bool dbg_set = false; !dbg_set) {
        dbg_set = true;
        const char* v = std::getenv("STRATA_I8M_DBG");
        const int d = v ? std::atoi(v) : 0;
        cudaMemcpyToSymbol(g_i8m_dbg, &d, sizeof d);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const unsigned tiles = (unsigned) ((n_q + TQN - 1) / TQN);
    tile_attn_i8m_kernel<PP, TQN><<<dim3(tiles, (unsigned) s.n_head_kv), TQN * 16, bytes, st>>>(
        q, pools, ids, steps, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn, (int) cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_tile_attn (i8m): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <bool I8>
bool launch_tile(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, int dev) {
    static bool attr[64] = {}, bad[64] = {};
    using Sm = typename std::conditional<I8, TSmemI8, TSmemF16>::type;
    const int bytes = (int) sizeof(Sm);
    if (bad[dev]) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(tile_attn_kernel<I8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            bad[dev] = true;
            return false;
        }
        attr[dev] = true;
        if (static bool said = false; !said) {
            said = true;
            std::fprintf(stderr, "strata prefill: QSA attention over each %d-query tile's union of selected cells (%s KV, FP16 tensor "
                                 "cores, %d B of shared memory a block; STRATA_QSA_TILE=0: the per-query kernel)\n", TQ,
                         I8 ? "int8" : "FP16", bytes);
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const unsigned tiles = (unsigned) ((n_q + TQ - 1) / TQ);
    tile_attn_kernel<I8><<<dim3(tiles, (unsigned) s.n_head_kv), 128, bytes, st>>>(
        q, pools, ids, steps, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn, (int) cap);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_tile_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

namespace {
// STRATA_TA_DUMP=<file> STRATA_TA_DUMP_CALL=<n>: the n-th int8 call's inputs (shapes, q, ids, steps, page table and the
// pages it reaches) written to <file> for bench/qsa_tile_attn_bench.cpp (ncu outside the engine); off by default
void ta_dump(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
             const QsaShapes& s, int64_t n_q, cudaStream_t st) {
    static const char* path = std::getenv("STRATA_TA_DUMP");
    static const int at = [] { const char* v = std::getenv("STRATA_TA_DUMP_CALL"); return v ? std::atoi(v) : 0; }();
    static int calls = 0;
    if (path == nullptr || calls++ != at) return;
    cudaStreamSynchronize(st);
    std::vector<int32_t> hs((size_t) n_q * kStepCount);
    cudaMemcpy(hs.data(), steps, hs.size() * 4, cudaMemcpyDeviceToHost);
    int64_t nkv = 0;
    for (int64_t i = 0; i < n_q; ++i) nkv = std::max<int64_t>(nkv, hs[(size_t) i * kStepCount + kStepNKv]);
    const int64_t npt = (nkv + s.page_size - 1) / s.page_size;
    std::vector<int32_t> pt((size_t) npt);
    cudaMemcpy(pt.data(), pools.page_table, pt.size() * 4, cudaMemcpyDeviceToHost);
    int32_t pmax = 0;
    for (int32_t v : pt) pmax = std::max(pmax, v);
    const size_t page_b = (size_t) s.n_head_kv * s.page_size * s.head_dim, page_s = (size_t) s.n_head_kv * s.page_size * (s.head_dim / 64);
    FILE* f = std::fopen(path, "wb");
    if (f == nullptr) return;
    const int64_t hdr[8] = {n_q, cap, s.n_head, s.n_head_kv, s.head_dim, s.page_size, npt, (int64_t) pmax + 1};
    std::fwrite(hdr, sizeof hdr, 1, f);
    auto put = [&](const void* d, size_t bytes) {
        std::vector<char> h(bytes);
        cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost);
        std::fwrite(h.data(), 1, bytes, f);
    };
    put(q, (size_t) n_q * s.n_head * s.head_dim * 4);
    put(ids, (size_t) n_q * cap * 4);
    std::fwrite(hs.data(), 4, hs.size(), f);
    std::fwrite(pt.data(), 4, pt.size(), f);
    const size_t np = (size_t) pmax + 1;
    put(pools.k_q, np * page_b);
    put(pools.v_q, np * page_b);
    put(pools.k_scale, np * page_s * 2);
    put(pools.v_scale, np * page_s * 2);
    std::fclose(f);
    std::fprintf(stderr, "qsa_tile_attn: call %d dumped to %s (n_q %lld, n_kv %lld, %zu pages)\n", at, path, (long long) n_q,
                 (long long) nkv, np);
}
}  // namespace

bool qsa_tile_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                   const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (!kTileGeom) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_QSA_TILE");
        return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v);
    }();
    if (env == 0) return false;
    if (n_q <= 0) return true;
    if (qsa_pools_fp8(pools) || pools.k_q4 != nullptr || pools.v_q4 != nullptr || pools.page_table == nullptr) return false;
    const bool i8 = pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr;
    const bool f16 = pools.k_q == nullptr && pools.v_q == nullptr && pools.k_pool != nullptr && pools.v_pool != nullptr;
    if (!i8 && !f16) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) GG * s.n_head_kv || s.page_size <= 0 || s.page_size % 4 != 0 || cap <= 0 ||
        ids == nullptr || steps == nullptr)
        return false;
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (cc[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cc[dev] = major > 0 ? strata::cc_major_of(major) : -1;   // STRATA_EMULATE_CC counts (sm_75: qsa_prompt_attn)
    }
    if (cc[dev] < 8) return false;
    if (i8) ta_dump(q, pools, ids, steps, cap, s, n_q, (cudaStream_t) stream);
    if (i8 && i8m_mode() != 0) {
        const cudaStream_t cs = (cudaStream_t) stream;
        const int pp = i8m_planes(), tq = i8m_tq();
        const bool ok = pp == 3 ? (tq == 16 ? launch_i8m<3, 16>(q, pools, ids, steps, cap, s, attn, n_q, cs, dev)
                                            : launch_i8m<3, 8>(q, pools, ids, steps, cap, s, attn, n_q, cs, dev))
                                : (tq == 16 ? launch_i8m<2, 16>(q, pools, ids, steps, cap, s, attn, n_q, cs, dev)
                                            : launch_i8m<2, 8>(q, pools, ids, steps, cap, s, attn, n_q, cs, dev));
        if (ok) return true;
    }
    return i8 ? launch_tile<true>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream, dev)
              : launch_tile<false>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream, dev);
}

}  // namespace strata::kernels
