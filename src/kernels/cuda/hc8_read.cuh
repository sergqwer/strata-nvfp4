// src/kernels/cuda/hc8_read.cuh - included by fused_gr.cu inside its anonymous namespace (GrMulti, gr_q8_tail, the
// PDL helpers).  The hyper-connection read of a verify window on 8-bit weights, built for NVIDIA sm_120
// (STRATA_HC_Q8=1 on CUDA; STRATA_HC8_NV=0 keeps the gfx12-built Q8_0 kernels above).  See NOTES-hc8.md.
//
// Weights: the Q8_0 copies of w_down / w_up, repacked in place at load (fused_gr_hc8_repack) into the int8 codes,
// row-major and 16-byte aligned, followed by one fp16 scale per 32 codes (block order) - the same bytes as Q8_0, so
// the same VRAM.  Activations fp32, every sum fp32; w_inject stays bf16.
//
//   down (NRG + 1 row groups x NS column slices = 11 x 20 blocks): a block stages R' = R + bo_prev 2 sigmoid(inj_prev / hc)
//        times w_norm for its 512 columns and every token (and the slice's sums of squares), then 32 rows (4 a warp,
//        a lane 16 codes = one half Q8_0 block) dot them; the (row, token) partials of a warp in one transposed butterfly
//        (each sum warp_sum's tree).  The last block of a row group (an arrival counter) adds the 20 slices in a fixed
//        order and writes lo = silu(sum_c rs[c] p_c / hc) - and the inject group inject_out and rs.
//   up   (160 blocks of 16 columns x 4 streams, 8 rows a warp, v4's layout): the int8 rows (a lane 8 codes, lanes 0-7
//        also the last 64) against lo, the 8 rows of a warp reduced by v4's butterfly; mixed and R_out as v4; the q8_1
//        image of mixed by gr_q8_tail when the caller asks for it.
// Every token's outputs come from the same operations in the same order whatever the window width T and the token's
// column in it (the explicit _rn intrinsics keep the compiler from contracting differently in the T instantiations).
#if !defined(__HIPCC__)
namespace hc8 {

constexpr int SL = 512;              // columns per down slice (a lane: 16)
constexpr int NS = D / SL;           // 20 slices
constexpr int SPS = N / SL;          // 5 per stream
constexpr int RPW = 4;               // down rows per warp
constexpr int RPB = WARPS * RPW;     // 32 rows per block
constexpr int NRG = LR / RPB;        // 10 row groups; group NRG = the inject rows
constexpr int PRS = LR + HC;         // partial rows per (token, slice)
constexpr int UPC = 16;              // up block columns (x 4 streams = 64 rows, 8 a warp)
constexpr int UPB = N / UPC;         // 160 up blocks
constexpr int UPR = LR / 32;         // scales per up row (10)
constexpr int NSLOT = 64;            // counter sets (one per stream that reads: verifier, MTP, every batch slot's stream;
                                     // 8 overflowed with --batch 8 + the MTP drafter, qwen4-int merge 2026-12-06)
static_assert(N % SL == 0 && LR % RPB == 0 && SL == 32 * 16, "hc8 down geometry");
// Any low rank that is a multiple of 64 from 256 to 512 (Flash-Next 320: the quarter-row up kernel's 5 x 16 codes a lane;
// q4_lite 256: 4 x 16), 4 streams of 16 up columns.  The INJF down variant (STRATA_HC8_DOWN=1) needs LR % 40 == 0 (kInjfOk).
constexpr bool kGeomOk = LR % 64 == 0 && LR >= 256 && LR <= 512 && HC * UPC == 8 * WARPS && UPC == UPM_COLS;
constexpr bool kInjfOk = LR % (WARPS * 5) == 0;
static_assert(THREADS == 256 && SL / 4 == 128, "two tokens staged per pass");

__device__ unsigned g_cnt[NSLOT][NRG + 1];   // arrivals per row group; the last block resets its counter

// 4 int8 codes -> 4 exact floats without I2F: the biased byte under 2^23's exponent, minus 2^23 + 128
__device__ __forceinline__ void i8x4(uint32_t w, float* f) {
    const uint32_t u = w ^ 0x80808080u;
    f[0] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7540)), 8388736.0f);
    f[1] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7541)), 8388736.0f);
    f[2] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7542)), 8388736.0f);
    f[3] = __fsub_rn(__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7543)), 8388736.0f);
}
__device__ __forceinline__ float h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }

// The total of S slots (a power of two <= 32) over the warp: a lane ends with slot lane >> (5 - log2 S).  At every level
// a lane keeps half of its slots and adds its partner's partial of each kept slot, so every slot's sum is warp_sum's
// tree (pairs by lane bit 4, then 3, 2, 1, 0; a + b == b + a), whatever S is.
template <int S, int O>
__device__ __forceinline__ float tsum_lvl(const float* v, int lane) {
    if constexpr (O == 0) {
        static_assert(S == 1, "every slot reduced");
        return v[0];
    } else if constexpr (S == 1) {
        float x = v[0];
#pragma unroll
        for (int o = O; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
        return x;
    } else {
        constexpr int H = S / 2;
        float w[H];
        const bool up = (lane & O) != 0;
#pragma unroll
        for (int j = 0; j < H; ++j) {
            const float send = up ? v[j] : v[H + j], keep = up ? v[H + j] : v[j];
            w[j] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, O));
        }
        return tsum_lvl<H, O / 2>(w, lane);
    }
}
template <int S>
__device__ __forceinline__ float tsum(const float (&v)[S], int lane) {
    static_assert(S >= 1 && S <= 32 && (S & (S - 1)) == 0, "slots: a power of two");
    return tsum_lvl<S, 16>(v, lane);
}
// the lane shift of tsum's slot: slot = lane >> tsum_sh(S)
__host__ __device__ constexpr int tsum_sh(int S) { return S == 32 ? 0 : S == 16 ? 1 : S == 8 ? 2 : S == 4 ? 3 : S == 2 ? 4 : 5; }
__host__ __device__ constexpr int pow2_ge(int x) { int p = 1; while (p < x) p *= 2; return p; }

// 16 codes against 16 staged activations, one fma chain in index order
__device__ __forceinline__ float dot16(const float* w, const float4 x0, const float4 x1, const float4 x2, const float4 x3) {
    float d = __fmul_rn(w[0], x0.x);
    d = __fmaf_rn(w[1], x0.y, d);  d = __fmaf_rn(w[2], x0.z, d);  d = __fmaf_rn(w[3], x0.w, d);
    d = __fmaf_rn(w[4], x1.x, d);  d = __fmaf_rn(w[5], x1.y, d);  d = __fmaf_rn(w[6], x1.z, d);  d = __fmaf_rn(w[7], x1.w, d);
    d = __fmaf_rn(w[8], x2.x, d);  d = __fmaf_rn(w[9], x2.y, d);  d = __fmaf_rn(w[10], x2.z, d); d = __fmaf_rn(w[11], x2.w, d);
    d = __fmaf_rn(w[12], x3.x, d); d = __fmaf_rn(w[13], x3.y, d); d = __fmaf_rn(w[14], x3.z, d); d = __fmaf_rn(w[15], x3.w, d);
    return d;
}
__device__ __forceinline__ float dot8(const float* w, const float4 x0, const float4 x1) {
    float d = __fmul_rn(w[0], x0.x);
    d = __fmaf_rn(w[1], x0.y, d); d = __fmaf_rn(w[2], x0.z, d); d = __fmaf_rn(w[3], x0.w, d);
    d = __fmaf_rn(w[4], x1.x, d); d = __fmaf_rn(w[5], x1.y, d); d = __fmaf_rn(w[6], x1.z, d); d = __fmaf_rn(w[7], x1.w, d);
    return d;
}
__device__ __forceinline__ float silu_(float x) { return __fdiv_rn(x, __fadd_rn(1.0f, __expf(-x))); }
__device__ __forceinline__ float sig_(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, __expf(-x))); }

// dec/front STRATA_EARLY_READ (PDL mode 2): the read is launched on a branch before the previous layer's combine, loads its
// weights, and its blocks wait here (thread 0) until the combine's blocks have all counted in m.gate.  The wait is bounded:
// past 2 s the sticky abort word is set, one message is printed and every later gate falls through (wrong results, no
// hang).  The last block to pass zeroes the gate and the pass count for the next use.  Activations the combine (or a kernel
// before it on another stream) wrote are then read through L2 (ld.cg), never a possibly stale L1 line.
__device__ unsigned g_er_abort;
__device__ __forceinline__ void er_pass(const GrMulti& m) {
    if (atomicAdd(m.gate_pass, 1u) == gridDim.x * gridDim.y - 1u) {
        atomicExch(const_cast<unsigned*>(m.gate), 0u);
        atomicExch(m.gate_pass, 0u);
    }
}
// late (dec-round3 D3 STRATA_ER_LATE_PASS, default 1): the block counts its pass with er_pass after its dots, so thread 0
// does not hold the block for that atomic's round trip right after the gate opens
__device__ __forceinline__ void er_gate(const GrMulti& m, bool late = false) {
    const unsigned* c = m.gate;
    auto ldacq = [](const unsigned* p) {
        unsigned v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    };
    if (ldacq(c) < m.gate_n) {
        unsigned long long t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (ldacq(c) < m.gate_n) {
            __nanosleep(64);   // 220 pollers of one line: keep the combine's own traffic moving
            if (*(volatile unsigned*) &g_er_abort != 0u) break;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
            if (t1 - t0 > 2000000000ull) {
                if (atomicExch(&g_er_abort, 1u) == 0u)
                    printf("strata early read: the combine's gate timed out (block %d, %u of %u): results invalid\n",
                           (int) (blockIdx.y * gridDim.x + blockIdx.x), *(volatile const unsigned*) c, m.gate_n);
                break;
            }
        }
    }
    if (!late) er_pass(m);
}
__device__ __forceinline__ bool er_late_pass_on(const GrMulti& m) { return (m.hc_flag & 2) != 0; }
__device__ __forceinline__ bool hc8_lostage_on(const GrMulti& m) { return (m.hc_flag & 4) != 0; }

// R rows a warp.  INJF = false: 10 row groups of 32 rows (R = 4) and an inject group (220 blocks, 2 a multiprocessor);
// INJF = true (STRATA_HC8_DOWN=1): R = 5, 8 row groups of 40 rows (160 blocks, one wave), inject row g in row group g's
// warp 7 (an extra row there).
template <int T, int PDL, int R = RPW, bool INJF = false>
__global__ void __launch_bounds__(THREADS, INJF ? 1 : 2) hc8_down_kernel(GrMulti m, const int8_t* __restrict__ qd,
                                                          const unsigned short* __restrict__ sd, float* __restrict__ part,
                                                          float* __restrict__ ssq, unsigned* __restrict__ cnt) {
    constexpr int RPB = WARPS * R, NRG = LR / RPB;
    static_assert(!kGeomOk || LR % RPB == 0 || (INJF && !kInjfOk), "row groups");   // (an INJF instance the launch never takes)
    __shared__ __align__(16) float xs[T][SL];   // float4 j of lane l's 16 columns at [j * 32 + l]
    __shared__ float red[8][T];
    __shared__ int s_last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, s = blockIdx.y, c = s / SPS;
    const int col0 = s * SL, ccol0 = col0 - c * N;
    const bool inj = !INJF && rg == NRG;
    const bool active = inj ? (warp < HC) : true;
    // INJF: this warp also reads inject row rg
    const bool xinj = INJF && warp == WARPS - 1 && rg < HC && m.a[0].w_inject != nullptr;
    // the weights first: they depend on nothing a kernel before writes
    uint4 wq[R];
    unsigned short wsc[R];
    uint4 wi0 = make_uint4(0, 0, 0, 0), wi1 = wi0;
    if (!inj) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = rg * RPB + warp * R + r;
            wq[r] = __ldg(reinterpret_cast<const uint4*>(qd + (size_t) row * D + col0) + lane);
            wsc[r] = __ldg(sd + (size_t) row * (D / 32) + col0 / 32 + (lane >> 1));
        }
    }
    if (inj ? active : xinj) {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) (inj ? warp : rg) * D + col0 + 16 * lane);
        wi0 = __ldg(w4);
        wi1 = __ldg(w4 + 1);
    }
    // w_norm and the per-token constants of this thread's staging chunk (float4 i = t & 127, tokens t >> 7, + 2, ...)
    const int i4 = t & 127, k0 = t >> 7;
    const float4 g4 = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col0) + i4);
    constexpr int KP = (T + 1) / 2;   // staging passes
    float4 rr[KP], bb[KP];
    float gw[KP];
    if constexpr (PDL == 2) {   // dec/front: after the combine's gate; `up` launches only then (no spinning dependents)
        gr_pdl_wait();
        // R and inj_prev are the previous read's (before the branch's fork in graph order), only bo_prev is the combine's:
        // those two before the gate; and `up`'s weights into L2, a slice a block
        if (t == 0) {
            const size_t tot = ((size_t) D * LR + (size_t) D * UPR * 2) & ~(size_t) 15;
            const unsigned nb = gridDim.x * gridDim.y, bi = blockIdx.y * gridDim.x + blockIdx.x;
            const size_t per = ((tot + nb - 1) / nb + 15) & ~(size_t) 15, o = (size_t) bi * per;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900   // a hint: the bulk prefetch exists from sm_90
            if (o < tot)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(reinterpret_cast<const uint8_t*>(m.a[0].q8_up) + o),
                             "r"((unsigned) (o + per <= tot ? per : tot - o)) : "memory");
#endif
        }
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            const int k = k0 + 2 * p;
            if (k < T) {
                const FusedGrArgs& a = m.a[k];
                rr[p] = __ldcg(reinterpret_cast<const float4*>(a.R + col0) + i4);
                gw[p] = __ldcg(a.apply ? a.inj_prev + c : a.R);
            }
        }
        if (t == 0) er_gate(m, er_late_pass_on(m));
        __syncthreads();
        gr_pdl_launch_dependents();
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            const int k = k0 + 2 * p;
            if (k < T) {
                const FusedGrArgs& a = m.a[k];
                bb[p] = __ldcg(reinterpret_cast<const float4*>(a.apply ? a.bo_prev + ccol0 : a.R + col0) + i4);
            }
        }
    } else {
        if constexpr (PDL) {
            gr_pdl_launch_dependents();
            gr_pdl_wait();
        }
#pragma unroll
        for (int p = 0; p < KP; ++p) {
            const int k = k0 + 2 * p;
            if (k < T) {
                const FusedGrArgs& a = m.a[k];
                rr[p] = __ldg(reinterpret_cast<const float4*>(a.R + col0) + i4);
                // unconditional loads (R again when there is no pending write): the tokens' round trips overlap
                bb[p] = __ldg(reinterpret_cast<const float4*>(a.apply ? a.bo_prev + ccol0 : a.R + col0) + i4);
                gw[p] = __ldg(a.apply ? a.inj_prev + c : a.R);
            }
        }
    }
    // the codes as floats while the activations are in flight
    float wf[R][16], wfi[16];
    if (!inj) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            i8x4(wq[r].x, wf[r]); i8x4(wq[r].y, wf[r] + 4); i8x4(wq[r].z, wf[r] + 8); i8x4(wq[r].w, wf[r] + 12);
        }
    }
    {
        const uint32_t u[8] = {wi0.x, wi0.y, wi0.z, wi0.w, wi1.x, wi1.y, wi1.z, wi1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wfi[2 * j] = __uint_as_float(u[j] << 16);
            wfi[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
        }
    }
    float ssp[KP];
#pragma unroll
    for (int p = 0; p < KP; ++p) {
        const int k = k0 + 2 * p;
        ssp[p] = 0.0f;
        if (k < T) {
            float4 r = rr[p];
            if (m.a[k].apply) {
                const float w = __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(gw[p], (float) HC)));
                const float4 b = bb[p];
                r.x = __fmaf_rn(b.x, w, r.x); r.y = __fmaf_rn(b.y, w, r.y);
                r.z = __fmaf_rn(b.z, w, r.z); r.w = __fmaf_rn(b.w, w, r.w);
            }
            float q = __fmul_rn(r.x, r.x);
            q = __fmaf_rn(r.y, r.y, q); q = __fmaf_rn(r.z, r.z, q); q = __fmaf_rn(r.w, r.w, q);
            ssp[p] = q;
            reinterpret_cast<float4*>(xs[k])[(i4 & 3) * 32 + (i4 >> 2)] =
                make_float4(__fmul_rn(r.x, g4.x), __fmul_rn(r.y, g4.y), __fmul_rn(r.z, g4.z), __fmul_rn(r.w, g4.w));
        }
    }
#pragma unroll
    for (int p = 0; p < KP; ++p) {
        const int k = k0 + 2 * p;
        if (k < T) {
            const float v = warp_sum(ssp[p]);
            if (lane == 0) red[warp][k] = v;
        }
    }
    __syncthreads();
    if (t < T) {   // the slice's sum of squares: warps 0-3 (even tokens) or 4-7 (odd), in order
        const int w0 = (t & 1) * 4;
        float v = __fadd_rn(__fadd_rn(__fadd_rn(red[w0][t], red[w0 + 1][t]), red[w0 + 2][t]), red[w0 + 3][t]);
        ssq[((size_t) rg * kFusedGrMaxT + t) * NS + s] = v;
    }
    if (active) {
        constexpr int TP = pow2_ge(T);
        if (!inj) {
            constexpr int S = R * TP;
            float sc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) sc[r] = h2f(wsc[r]);
            if constexpr (S <= 32 && (S & (S - 1)) == 0) {   // every (row, token) of the warp in one butterfly
                float v[S];
#pragma unroll
                for (int j = 0; j < S; ++j) v[j] = 0.0f;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4* xp = reinterpret_cast<const float4*>(xs[k]);
                    const float4 x0 = xp[lane], x1 = xp[32 + lane], x2 = xp[64 + lane], x3 = xp[96 + lane];
#pragma unroll
                    for (int r = 0; r < R; ++r) v[r * TP + k] = __fmul_rn(sc[r], dot16(wf[r], x0, x1, x2, x3));
                }
                const float tot = tsum<S>(v, lane);
                constexpr int SH = tsum_sh(S);
                const int slot = lane >> SH, r = slot / TP, k = slot - r * TP;
                if ((lane & ((1 << SH) - 1)) == 0 && k < T)
                    part[((size_t) k * NS + s) * PRS + rg * RPB + warp * R + r] = tot;
            } else {   // a butterfly a row (the same tree per slot)
                float v[R][TP];
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int j = 0; j < TP; ++j) v[r][j] = 0.0f;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4* xp = reinterpret_cast<const float4*>(xs[k]);
                    const float4 x0 = xp[lane], x1 = xp[32 + lane], x2 = xp[64 + lane], x3 = xp[96 + lane];
#pragma unroll
                    for (int r = 0; r < R; ++r) v[r][k] = __fmul_rn(sc[r], dot16(wf[r], x0, x1, x2, x3));
                }
                constexpr int SH = tsum_sh(TP);
                const int k = lane >> SH;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float tot = tsum<TP>(v[r], lane);
                    if ((lane & ((1 << SH) - 1)) == 0 && k < T)
                        part[((size_t) k * NS + s) * PRS + rg * RPB + warp * R + r] = tot;
                }
            }
        }
        if (inj || xinj) {
            float v[TP];
#pragma unroll
            for (int j = 0; j < TP; ++j) v[j] = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4* xp = reinterpret_cast<const float4*>(xs[k]);
                v[k] = dot16(wfi, xp[lane], xp[32 + lane], xp[64 + lane], xp[96 + lane]);
            }
            const float tot = tsum<TP>(v, lane);
            constexpr int SH = tsum_sh(TP);
            const int k = lane >> SH;
            if ((lane & ((1 << SH) - 1)) == 0 && k < T) part[((size_t) k * NS + s) * PRS + LR + (inj ? warp : rg)] = tot;
        }
    }
    if constexpr (PDL == 2)
        if (t == 0 && er_late_pass_on(m)) er_pass(m);   // D3: the gate's pass count, after the dots
    // the last block of the row group adds the slices
    __threadfence();
    __syncthreads();
    if (t == 0) s_last = atomicAdd(cnt + rg, 1u) == (unsigned) (NS - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (t == 0) cnt[rg] = 0u;
    if (!inj) {
        for (int i = t; i < RPB * T; i += THREADS) {
            const int k = i / RPB, row = rg * RPB + (i - k * RPB);
            const FusedGrArgs& a = m.a[k];
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float ss = 0.0f, p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS; ++j) {
                    ss = __fadd_rn(ss, __ldcg(ssq + ((size_t) rg * kFusedGrMaxT + k) * NS + cc * SPS + j));
                    p = __fadd_rn(p, __ldcg(part + ((size_t) k * NS + cc * SPS + j) * PRS + row));
                }
                const float rsc = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float) N), a.eps));
                sum = __fmaf_rn(rsc, p, sum);
                if (rg == 0 && row < HC && cc == row && (INJF || a.w_inject == nullptr)) a.rs[cc] = rsc;   // no inject group: rs here
            }
            const float x = __fdiv_rn(sum, (float) HC);
            a.lo[row] = silu_(x);
        }
    }
    // the inject rows: the inject group's (t < HC T), or INJF's row rg (t < T)
    const bool itail = inj ? t < HC * T : (INJF && rg < HC && m.a[0].w_inject != nullptr && t < T);
    if (itail) {
        const int k = inj ? t / HC : t, ci = inj ? t - k * HC : rg;
        const FusedGrArgs& a = m.a[k];
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float ss = 0.0f, p = 0.0f;
#pragma unroll
            for (int j = 0; j < SPS; ++j) {
                ss = __fadd_rn(ss, __ldcg(ssq + ((size_t) rg * kFusedGrMaxT + k) * NS + cc * SPS + j));
                p = __fadd_rn(p, __ldcg(part + ((size_t) k * NS + cc * SPS + j) * PRS + LR + ci));
            }
            const float rsc = rsqrtf(__fadd_rn(__fdiv_rn(ss, (float) N), a.eps));
            sum = __fmaf_rn(rsc, p, sum);
            if (inj && cc == ci) a.rs[cc] = rsc;
        }
        a.inject_out[ci] = sum;
    }
}

template <int T, bool PDL>
__global__ void __launch_bounds__(THREADS) hc8_up_kernel(GrMulti m, const int8_t* __restrict__ qu,
                                                        const unsigned short* __restrict__ su) {
    __shared__ __align__(16) float lo[T][LR];   // two planes: floats 0-3 and 4-7 of every chunk of 8 apart
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPC;
    constexpr int RW = 8;   // rows per warp: row warp + q * WARPS
    uint2 wa[RW], wb[RW];
    unsigned short sa[RW], sb[RW];
    const bool two = lane < LR / 8 - 32;   // lanes 0-7: also chunk 32 + lane
#pragma unroll
    for (int q = 0; q < RW; ++q) {
        const int r = warp + q * WARPS, c = r / UPC, dd = r - c * UPC, i = c * N + d0 + dd;
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
        wa[q] = __ldg(w2 + lane);
        sa[q] = __ldg(su + (size_t) i * UPR + (lane >> 2));
        wb[q] = two ? __ldg(w2 + 32 + lane) : make_uint2(0, 0);
        sb[q] = two ? __ldg(su + (size_t) i * UPR + 8 + (lane >> 2)) : (unsigned short) 0;
    }
    const int qo = (lane >> 2) & 7, ko = lane & 3;
    const int ro = warp + qo * WARPS, co = ro / UPC, ddo = ro - co * UPC, io = co * N + d0 + ddo;
    const float wn = __ldg(m.a[0].w_norm + io);
    if constexpr (PDL) gr_pdl_wait();   // lo / rs / inject are `down`'s, R and the rest the kernels' before
    float rvq[2] = {0.0f, 0.0f}, boq[2] = {0.0f, 0.0f}, ipq[2] = {0.0f, 0.0f};
    bool apq[2] = {false, false};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = ko + 4 * j;
        if (k < T) {
            const FusedGrArgs& a = m.a[k];
            apq[j] = a.apply;
            rvq[j] = __ldg(a.R + io);
            boq[j] = __ldg(a.apply ? a.bo_prev + d0 + ddo : a.R + io);
            ipq[j] = __ldg(a.apply ? a.inj_prev + co : a.R + io);
        }
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo[k][((r & 7) >> 2) * (LR / 2) + (r >> 3) * 4 + (r & 3)] = __ldg(m.a[k].lo + r);
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = __ldg(m.a[k].rs + c);
    }
    // the codes as floats (once for every token)
    float fa[RW][8], fb[RW][8], ca[RW], cb[RW];
#pragma unroll
    for (int q = 0; q < RW; ++q) {
        i8x4(wa[q].x, fa[q]); i8x4(wa[q].y, fa[q] + 4);
        i8x4(wb[q].x, fb[q]); i8x4(wb[q].y, fb[q] + 4);
        ca[q] = h2f(sa[q]);
        cb[q] = h2f(sb[q]);
    }
    __syncthreads();
    float mine[2] = {0.0f, 0.0f};
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float4* lp = reinterpret_cast<const float4*>(lo[k]);
        const float4 la0 = lp[lane], la1 = lp[LR / 8 + lane];
        float4 lb0 = make_float4(0.f, 0.f, 0.f, 0.f), lb1 = lb0;
        if (two) { lb0 = lp[32 + lane]; lb1 = lp[LR / 8 + 32 + lane]; }
        float sv[RW];
#pragma unroll
        for (int q = 0; q < RW; ++q) {
            float acc = __fmul_rn(ca[q], dot8(fa[q], la0, la1));
            if (two) acc = __fmaf_rn(cb[q], dot8(fb[q], lb0, lb1), acc);
            sv[q] = acc;
        }
        float h4[4], h2[2];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float send = b4 ? sv[r] : sv[4 + r];
            h4[r] = __fadd_rn(b4 ? sv[4 + r] : sv[r], __shfl_xor_sync(0xffffffffu, send, 16));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float send = b3 ? h4[r] : h4[2 + r];
            h2[r] = __fadd_rn(b3 ? h4[2 + r] : h4[r], __shfl_xor_sync(0xffffffffu, send, 8));
        }
        float fin;
        {
            const float send = b2 ? h2[0] : h2[1];
            fin = __fadd_rn(b2 ? h2[1] : h2[0], __shfl_xor_sync(0xffffffffu, send, 4));
        }
        fin = __fadd_rn(fin, __shfl_xor_sync(0xffffffffu, fin, 2));
        fin = __fadd_rn(fin, __shfl_xor_sync(0xffffffffu, fin, 1));   // row qo's sum for token k
        if ((k & 3) == ko) mine[k >> 2] = fin;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = ko + 4 * j;
        if (k < T) {
            float rv = rvq[j];
            if (apq[j]) {
                rv = __fmaf_rn(boq[j], __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ipq[j], (float) HC))), rv);
                m.a[k].R_out[io] = rv;
            }
            const float x = __fmul_rn(__fmul_rn(rv, wn), rsS[k][co]);
            g[k][co][ddo] = __fmul_rn(x, sig_(mine[j]));
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPC; i += THREADS) {
        const int k = i / UPC, col = i - k * UPC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum = __fadd_rn(sum, g[k][c][col]);
        m.a[k].mixed[d0 + col] = __fdiv_rn(sum, (float) HC);
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

// `up`, quarter rows (the default; STRATA_HC8_UP=0: the mapping above): a warp 8 contiguous rows, a lane a quarter of one (80 codes = 5 x 16, lanes 4 i ..
// 4 i + 3 row i), so no lane idles and a lane does 80 of a token's FMAs (the mapping above: 128, lanes 8-31 half idle).
// lo in shared memory in quarters 84 floats apart (the 4 quarters a load reads sit in different banks).  The 4 quarter
// sums of a row added by two shuffles, (q0 + q1) + (q2 + q3).
constexpr int UQ = LR / 4, UQP = UQ + 4, NQ = UQ / 16;   // Flash-Next: 80, 84, 5
template <int T, int PDL>
__global__ void __launch_bounds__(THREADS) hc8_upq_kernel(GrMulti m, const int8_t* __restrict__ qu,
                                                         const unsigned short* __restrict__ su) {
    __shared__ __align__(16) float lo[T][4 * UQP];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPC;
    const int ri = lane >> 2, j = lane & 3;                       // row within the warp, quarter
    const int c = warp >> 1, dd = (warp & 1) * 8 + ri, io = c * N + d0 + dd;
    const uint4* w4 = reinterpret_cast<const uint4*>(qu + (size_t) io * LR + j * UQ);
    uint4 wq[NQ];
    unsigned short sq[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        wq[q] = __ldg(w4 + q);
        sq[q] = __ldg(su + (size_t) io * UPR + ((j * UQ + 16 * q) >> 5));
    }
    const float wn = __ldg(m.a[0].w_norm + io);
    const int ko = j;   // this lane's tokens in the epilogue: ko, ko + 4
    float rvq[2] = {0.0f, 0.0f}, boq[2] = {0.0f, 0.0f}, ipq[2] = {0.0f, 0.0f};
    bool apq[2] = {false, false};
    if constexpr (PDL == 2) {   // dec/front: R (only this thread writes R_out[io]) and inj_prev are not `down`'s: before its wait
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int k = ko + 4 * e;
            if (k < T) {
                const FusedGrArgs& a = m.a[k];
                rvq[e] = __ldcg(a.R + io);
                ipq[e] = __ldcg(a.apply ? a.inj_prev + c : a.R + io);
            }
        }
    }
    if constexpr (PDL) {
        gr_pdl_launch_dependents();   // dec/host round 7: the next kernel (gdn_mid) may start loading its weights now
        gr_pdl_wait();
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int k = ko + 4 * e;
        if (k < T) {
            const FusedGrArgs& a = m.a[k];
            apq[e] = a.apply;
            if constexpr (PDL == 2) {
                boq[e] = __ldcg(a.apply ? a.bo_prev + d0 + dd : a.R + io);
            } else {
                rvq[e] = __ldg(a.R + io);
                boq[e] = __ldg(a.apply ? a.bo_prev + d0 + dd : a.R + io);
                ipq[e] = __ldg(a.apply ? a.inj_prev + c : a.R + io);
            }
        }
    }
    if (hc8_lostage_on(m)) {   // D3 STRATA_HC8_LOSTAGE (default 1): every lo load in flight before the first store
        constexpr int NLO = (T * LR + THREADS - 1) / THREADS;   // (the loop below waits a round trip per pass)
        float lv[NLO];
#pragma unroll
        for (int j = 0; j < NLO; ++j) {
            const int i = t + j * THREADS;
            if (i < T * LR) {
                const int k = i / LR;
                lv[j] = __ldg(m.a[k].lo + (i - k * LR));
            }
        }
#pragma unroll
        for (int j = 0; j < NLO; ++j) {
            const int i = t + j * THREADS;
            if (i < T * LR) {
                const int k = i / LR, r = i - k * LR, qq = r / UQ;
                lo[k][qq * UQP + (r - qq * UQ)] = lv[j];
            }
        }
    } else {
        for (int i = t; i < T * LR; i += THREADS) {
            const int k = i / LR, r = i - k * LR, qq = r / UQ;
            lo[k][qq * UQP + (r - qq * UQ)] = __ldg(m.a[k].lo + r);
        }
    }
    if (t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        rsS[k][cc] = __ldg(m.a[k].rs + cc);
    }
    float wf[NQ][16], sc[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        i8x4(wq[q].x, wf[q]); i8x4(wq[q].y, wf[q] + 4); i8x4(wq[q].z, wf[q] + 8); i8x4(wq[q].w, wf[q] + 12);
        sc[q] = h2f(sq[q]);
    }
    __syncthreads();
    float mine[2] = {0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float4* lp = reinterpret_cast<const float4*>(lo[k] + j * UQP);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float d = dot16(wf[q], lp[4 * q], lp[4 * q + 1], lp[4 * q + 2], lp[4 * q + 3]);
            acc = q == 0 ? __fmul_rn(sc[0], d) : __fmaf_rn(sc[q], d, acc);
        }
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));   // the row's sum in all 4 lanes
        if ((k & 3) == ko) mine[k >> 2] = acc;
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int k = ko + 4 * e;
        if (k < T) {
            float rv = rvq[e];
            if (apq[e]) {
                rv = __fmaf_rn(boq[e], __fmul_rn(2.0f, sigmoidf_(__fdiv_rn(ipq[e], (float) HC))), rv);
                m.a[k].R_out[io] = rv;
            }
            const float x = __fmul_rn(__fmul_rn(rv, wn), rsS[k][c]);
            g[k][c][dd] = __fmul_rn(x, sig_(mine[e]));
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPC; i += THREADS) {
        const int k = i / UPC, col = i - k * UPC;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum = __fadd_rn(sum, g[k][cc][col]);
        m.a[k].mixed[d0 + col] = __fdiv_rn(sum, (float) HC);
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}
inline int hc8_down_variant() {
    static const int v = [] { const char* e = std::getenv("STRATA_HC8_DOWN"); return e != nullptr ? std::atoi(e) : 0; }();
    return v;
}
inline int hc8_up_variant() {
    static const int v = [] { const char* e = std::getenv("STRATA_HC8_UP"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}

// dec-round3 D3 switches (default 1, =0 the old path; the fused_gr_set_* test hooks override them): STRATA_HC8_LOSTAGE
// upq stages lo with all its loads in flight; STRATA_ER_LATE_PASS the early read counts its gate pass after the dots.
inline int& hc8_lostage_ref() { static int v = -2; return v; }
inline int& er_late_pass_ref() { static int v = -2; return v; }
inline bool hc8_switch(int& v, const char* name) {
    if (v == -2) { const char* e = std::getenv(name); v = e != nullptr ? (std::atoi(e) != 0) : 1; }
    return v != 0;
}
template <int T>
cudaError_t launch_t(const GrMulti& m0, const int8_t* qd, const int8_t* qu, float* scratch, unsigned* cnt, cudaStream_t st,
                     bool pdl, unsigned long long* stamp_buf, int stamp_i0, bool gated = false) {
    GrMulti m = m0;
    m.hc_flag = (unsigned char) ((gated && hc8_switch(er_late_pass_ref(), "STRATA_ER_LATE_PASS") ? 2 : 0) |
                                 (hc8_switch(hc8_lostage_ref(), "STRATA_HC8_LOSTAGE") ? 4 : 0));
    const unsigned short* sd = reinterpret_cast<const unsigned short*>(qd + (size_t) LR * D);
    const unsigned short* su = reinterpret_cast<const unsigned short*>(qu + (size_t) LR * D);
    float* part = scratch;
    float* ssq = scratch + (size_t) T * NS * PRS;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cd = {};
    const bool injf = kInjfOk && hc8_down_variant() == 1;
    cd.gridDim = injf ? dim3(LR / (WARPS * 5), NS) : dim3(NRG + (m.a[0].w_inject != nullptr ? 1 : 0), NS);
    cd.blockDim = dim3(THREADS);
    cd.stream = st;
    cd.attrs = pdl ? attr : nullptr;
    cd.numAttrs = pdl ? 1 : 0;
    cudaLaunchConfig_t cu = cd;
    cu.gridDim = dim3(UPB);
    if (gated) {   // dec/front STRATA_EARLY_READ: the default kernels only (hc8_gated_ok); a programmatic edge only after a kernel
        cd.attrs = pdl_launch_ok((const void*) hc8_down_kernel<T, 2>, st) ? attr : nullptr;
        cd.numAttrs = cd.attrs != nullptr ? 1 : 0;
        cu.attrs = attr;
        cu.numAttrs = 1;
        const cudaError_t eg = cudaLaunchKernelEx(&cd, hc8_down_kernel<T, 2>, m, qd, sd, part, ssq, cnt);
        if (eg != cudaSuccess) return eg;
        return cudaLaunchKernelEx(&cu, hc8_upq_kernel<T, 2>, m, qu, su);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    cudaError_t e = injf ? (pdl ? cudaLaunchKernelEx(&cd, hc8_down_kernel<T, true, 5, true>, m, qd, sd, part, ssq, cnt)
                                : cudaLaunchKernelEx(&cd, hc8_down_kernel<T, false, 5, true>, m, qd, sd, part, ssq, cnt))
                         : (pdl ? cudaLaunchKernelEx(&cd, hc8_down_kernel<T, true>, m, qd, sd, part, ssq, cnt)
                                : cudaLaunchKernelEx(&cd, hc8_down_kernel<T, false>, m, qd, sd, part, ssq, cnt));
    if (e != cudaSuccess) return e;
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    if (hc8_up_variant() == 1)
        return pdl ? cudaLaunchKernelEx(&cu, hc8_upq_kernel<T, true>, m, qu, su)
                   : cudaLaunchKernelEx(&cu, hc8_upq_kernel<T, false>, m, qu, su);
    return pdl ? cudaLaunchKernelEx(&cu, hc8_up_kernel<T, true>, m, qu, su)
               : cudaLaunchKernelEx(&cu, hc8_up_kernel<T, false>, m, qu, su);
}

}  // namespace hc8
#endif
