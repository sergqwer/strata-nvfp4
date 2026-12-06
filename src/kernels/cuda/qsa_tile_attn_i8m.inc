// src/kernels/cuda/qsa_tile_attn_i8m.inc - included by qsa_tile_attn.cu inside its anonymous namespace.
//
// The int8 K/V tile kernel on int8 tensor cores (sm_80+, m16n8k32): the same union walk, mask and online softmax as
// tile_attn_kernel<true>, but
//   q . k : q as 16-bit fixed point per row (two signed byte planes, X = hi * 256 + lo, |X| <= 127 * 256), K as its exact
//           int8 codes read from shared memory as they land (no FP16 copy); the int32 partial of each 64-dim group times
//           the K scale per 64 dims, in FP32.  (The FP16 kernel's q is FP16, 11 bits: this is finer.)
//   p . v : p times the V scale per (cell, 64 dims) as unsigned fixed point per (row, chunk, 64-dim group) with PP byte
//           planes (PP = 2: 16 bits, 3: 24 bits) against V's exact int8 codes, transposed in shared memory; int32 per
//           plane and chunk, joined in FP32.
// 2 blocks an SM (48 KB of shared memory), raw K double-buffered.  (A warp-pair split of the head dims, 8 warps and one
// block an SM, no spills: 64K attn 683 -> 728 ms, slower.)  Not bitwise the FP16-MMA kernel (another arithmetic).
#ifndef STRATA_I8M_MAGIC
#define STRATA_I8M_MAGIC 0
#endif
constexpr int M_CH = 32;          // cells per chunk (one k32 step of p . v)
constexpr int M_CB = M_CH / 4;
constexpr int M_VTS = M_CH + 16;  // vt row stride in bytes (48: conflict-free b-fragment reads)
static_assert(M_CH == CH, "the i8m kernel walks the union in the same chunks as tile_attn_kernel");

__device__ int g_i8m_dbg;   // STRATA_I8M_DBG (timing probe, results wrong): 1 no math, 2 no V transpose, 4 no K/V loads, 8 no p . v, 16 no q . k MMAs
template <int TQN>
struct TSmemI8M {
    using MT = typename std::conditional<(TQN > 8), unsigned long long, uint32_t>::type;
    int8_t rk[2][M_CH][HD];       // raw K codes, 16-byte pieces XOR-swizzled by the cell (as TSmemI8)
    int8_t rv[M_CH][HD];          // raw V codes, same swizzle
    int8_t vt[HD][M_VTS];         // V codes transposed [dim][logical cell] (see vt_cell)
    uint16_t rks[2][M_CH][4];
    uint16_t rvs[M_CH][4];
    float ks[M_CH][4];
    float vs[M_CH][4];
    MT cm[M_CB];
    USmemT<TQN, MT> u;
};

__device__ __forceinline__ void mma_s8s8(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if STRATA_TA_SM80
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
    __trap();
#endif
}
__device__ __forceinline__ void mma_u8s8(int* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if STRATA_TA_SM80
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
    __trap();
#endif
}
// the p . v k index (logical cell 0..31) -> the chunk's cell: thread tig's A bytes are the cells its q . k C fragments hold
// (2 tig, 2 tig + 1 of n-tiles 0 / 1 for k 4 tig .. + 3; of n-tiles 2 / 3 for k 16 + 4 tig .. + 3)
__device__ __forceinline__ int vt_cell(int k) {
    const int hi = k & 16, kk = k & 15, tg = kk >> 2, j = kk & 3;
    return hi + 2 * tg + (j & 1) + 8 * (j >> 1);
}
// |x| < 2^22: int -> float on the FP32/INT32 pipes (the conversion unit runs 16 a clock an SM, a quarter of them)
__device__ __forceinline__ float i2f_m(int x) { return __int_as_float(x + 0x4B400000) - 12582912.0f; }
// hi * 256 + lo with |hi|, |lo| < 2^22, exact while the sum fits FP32's 24 bits
__device__ __forceinline__ float join_m(int hi, int lo) {
#if STRATA_I8M_MAGIC
    return fmaf(i2f_m(hi), 256.0f, i2f_m(lo));
#else
    return (float) (hi * 256 + lo);
#endif
}
__device__ __forceinline__ uint32_t pack4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return (a & 255u) | ((b & 255u) << 8) | ((c & 255u) << 16) | ((d & 255u) << 24);
}

template <int PP, int TQN>
__global__ void __launch_bounds__(TQN * 16, TQN > 8 ? 1 : 2) tile_attn_i8m_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_q, int n_kv,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    using Sm = TSmemI8M<TQN>;
    using MT = typename Sm::MT;
    constexpr int NT = TQN * 16;   // threads: a warp per QW queries
    Sm& S = *reinterpret_cast<Sm*>(smem_raw);
    auto& u = S.u;
    const int q0 = blockIdx.x * TQN, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int n_head = n_kv * GG;
    const int j0 = warp * QW + gid / GG, h0 = gid % GG, j1 = warp * QW + (gid + 8) / GG, h1 = (gid + 8) % GG;
    const bool v0 = q0 + j0 < n_q, v1 = q0 + j1 < n_q;

    // q: rows j0/h0 (a0, a2) and j1/h1 (a1, a3), 8 k32 steps, hi and lo planes
    uint32_t qh[8][4], ql[8][4];
    float qd0, qd1;
    {
        const float* qr0 = q + ((size_t) (q0 + j0) * n_head + (size_t) kvh * GG + h0) * HD;
        const float* qr1 = q + ((size_t) (q0 + j1) * n_head + (size_t) kvh * GG + h1) * HD;
        float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int d = ks * 32 + hf * 16 + 4 * tig;
                if (v0) {
                    const float4 a = *reinterpret_cast<const float4*>(qr0 + d);
                    m0 = fmaxf(m0, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
                }
                if (v1) {
                    const float4 b = *reinterpret_cast<const float4*>(qr1 + d);
                    m1 = fmaxf(m1, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
                }
            }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
        constexpr float QF = 127.0f * 256.0f;
        const float i0 = m0 > 0.0f && m0 <= FLT_MAX ? QF / m0 : 0.0f, i1 = m1 > 0.0f && m1 <= FLT_MAX ? QF / m1 : 0.0f;
        qd0 = scale_log2 * (m0 > 0.0f ? m0 / QF : 0.0f);
        qd1 = scale_log2 * (m1 > 0.0f ? m1 / QF : 0.0f);
        auto split4 = [](float4 v, float inv, uint32_t& hi, uint32_t& lo) {
            const float vv[4] = {v.x, v.y, v.z, v.w};
            uint32_t h[4], l[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int X = __float2int_rn(vv[i] * inv);
                X = max(-32767, min(32767, X));
                const int hh = (X + 128) >> 8;
                h[i] = (uint32_t) hh;
                l[i] = (uint32_t) (X - hh * 256);
            }
            hi = pack4(h[0], h[1], h[2], h[3]);
            lo = pack4(l[0], l[1], l[2], l[3]);
        };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d = ks * 32 + 4 * tig;
            const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
            split4(v0 ? *reinterpret_cast<const float4*>(qr0 + d) : z, i0, qh[ks][0], ql[ks][0]);
            split4(v1 ? *reinterpret_cast<const float4*>(qr1 + d) : z, i1, qh[ks][1], ql[ks][1]);
            split4(v0 ? *reinterpret_cast<const float4*>(qr0 + d + 16) : z, i0, qh[ks][2], ql[ks][2]);
            split4(v1 ? *reinterpret_cast<const float4*>(qr1 + d + 16) : z, i1, qh[ks][3], ql[ks][3]);
        }
    }
    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float mr[2] = {-INFINITY, -INFINITY}, lr[2] = {0.0f, 0.0f};

    if (t < TQN) {
        u.ptr[t] = 0;
        u.nq[t] = q0 + t < n_q ? __ldg(steps + (size_t) (q0 + t) * kStepCount + kStepWidth) : 0;
    }
    __syncthreads();

    auto row_of = [&](int c, int cc) -> long long {
        const int blk = c * M_CB + (cc >> 2);
        if (blk >= u.U || (u.umask[blk] & ((MT) 0x1111111111111111ull << (cc & 3))) == (MT) 0) return -1;
        const int cell = u.ublk[blk] * 4 + (cc & 3);
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return (page * n_kv + kvh) * page_size + cell % page_size;
    };
    const int dbg = g_i8m_dbg;
    auto issue = [&](int c, int kb) {
        if (dbg & 4) { cp_commit(); return; }
        // each lane finds the row of chunk cell `lane` once (page table read, division); the pieces take it by shuffle
        // (the per-piece row_of was ~20% of the kernel's stall samples: 9 calls a thread a chunk, 16x redundant)
        const long long r_lane = row_of(c, lane);
#pragma unroll
        for (int i = 0; i < 1024 / NT; ++i) {
            const int idx = t + NT * i, kv = idx >> 9, cc = (idx >> 4) & 31, pc = idx & 15;
            const long long r = __shfl_sync(0xffffffffu, r_lane, cc);
            const size_t off = r >= 0 ? (size_t) r * HD + pc * 16 : 0;
            int8_t* dst = (kv == 0 ? &S.rk[kb][cc][0] : &S.rv[cc][0]) + ((pc ^ (cc & 15)) << 4);
            cp16(dst, (kv == 0 ? p.k_q : p.v_q) + off, r >= 0);
        }
        if (t < 64) {
            const int kv = t >> 5, cc = t & 31;
            const long long r = r_lane;   // (cc == lane)
            const size_t off = r >= 0 ? (size_t) r * (HD / KV_Q8_GROUP) : 0;
            cp8(kv == 0 ? &S.rks[kb][cc][0] : &S.rvs[cc][0], (kv == 0 ? p.k_scale : p.v_scale) + off, r >= 0);
        }
        cp_commit();
    };

    while (next_window<NT, TQN, MT>(u, ids, q0, cap, t, lane, warp)) {
        const int U = u.U;
        const int nch = (U + M_CB - 1) / M_CB;
        issue(0, 0);
        for (int c = 0; c < nch; ++c) {
            const int kb = c & 1;
            cp_wait_all();
            __syncthreads();
            // V raw -> vt [dim][logical cell]: thread = (4 dims, 4 logical cells), 4 of them
#pragma unroll
            for (int i = 0; i < 512 / NT && !(dbg & 2); ++i) {
                const int idx = t + NT * i;           // 512 = 64 dim quads x 8 cell quads
                const int dq = idx & 63, kq = idx >> 6;
                uint32_t w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int cell = vt_cell(kq * 4 + j);
                    const int pc = dq >> 2;
                    w[j] = *reinterpret_cast<const uint32_t*>(&S.rv[cell][((pc ^ (cell & 15)) << 4) + (dq & 3) * 4]);
                }
                // 4x4 byte transpose: out[d] = byte d of w[0..3]
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const uint32_t x01 = __byte_perm(w[0], w[1], d | ((4 + d) << 4)) & 0xffffu;
                    const uint32_t x23 = __byte_perm(w[2], w[3], d | ((4 + d) << 4)) & 0xffffu;
                    *reinterpret_cast<uint32_t*>(&S.vt[dq * 4 + d][kq * 4]) = x01 | (x23 << 16);
                }
            }
            if (t < 32) {
#pragma unroll
                for (int g = 0; g < 4; ++g) S.ks[t][g] = __half2float(__ushort_as_half(S.rks[kb][t][g]));
            } else if (t < 64) {
#pragma unroll
                for (int g = 0; g < 4; ++g) S.vs[t - 32][g] = __half2float(__ushort_as_half(S.rvs[t - 32][g]));
            } else if (t < 64 + M_CB) {
                const int blk = c * M_CB + (t - 64);
                S.cm[t - 64] = blk < U ? u.umask[blk] : (MT) 0;
            }
            __syncthreads();
            if (c + 1 < nch) issue(c + 1, kb ^ 1);   // rv / rvs / rk[kb ^ 1] are free now

            if (dbg & 1) continue;
            // ---- q . k: 4 n-tiles of 8 cells, 4 groups of 64 dims (2 k32 steps each)
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                    const int cell = nt * 8 + gid;
#pragma unroll
                    for (int k2 = 0; k2 < 2 && !(dbg & 16); ++k2) {
                        const int ks = g * 2 + k2;
                        const int pc0 = ks * 2, pc1 = ks * 2 + 1;   // 16-byte pieces of dims ks*32 .. +15, +16 .. +31   // 16-byte pieces of dims ks*32 .. +15, +16 .. +31
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&S.rk[kb][cell][((pc0 ^ (cell & 15)) << 4) + 4 * tig]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&S.rk[kb][cell][((pc1 ^ (cell & 15)) << 4) + 4 * tig]);
                        mma_s8s8(ch, qh[ks], b0, b1);
                        mma_s8s8(cl, ql[ks], b0, b1);
                    }
                    const int cc0 = nt * 8 + 2 * tig;
                    const float sa = S.ks[cc0][g], sb = S.ks[cc0 + 1][g];
                    s[nt][0] = fmaf(join_m(ch[0], cl[0]), sa, s[nt][0]);
                    s[nt][1] = fmaf(join_m(ch[1], cl[1]), sb, s[nt][1]);
                    s[nt][2] = fmaf(join_m(ch[2], cl[2]), sa, s[nt][2]);
                    s[nt][3] = fmaf(join_m(ch[3], cl[3]), sb, s[nt][3]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) { s[nt][0] *= qd0; s[nt][1] *= qd0; s[nt][2] *= qd1; s[nt][3] *= qd1; }
            // ---- mask + online softmax (tile_attn_kernel's)
            float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int cl2 = nt * 8 + 2 * tig + (e & 1), j = e < 2 ? j0 : j1;
                    if (((S.cm[cl2 >> 2] >> (4 * j + (cl2 & 3))) & 1) == 0) s[nt][e] = -INFINITY;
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
            // ---- p . v per 64-dim group
#pragma unroll
            for (int g = 0; g < 4 && !(dbg & 8); ++g) {
                // p' = p * vs[cell][g]; thread cells: nt * 8 + 2 tig + (e & 1)
                float pv[4][4];
                float pm[2] = {0.0f, 0.0f};
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int cc0 = nt * 8 + 2 * tig;
                    const float wa = S.vs[cc0][g], wb = S.vs[cc0 + 1][g];
                    pv[nt][0] = s[nt][0] * wa; pv[nt][1] = s[nt][1] * wb;
                    pv[nt][2] = s[nt][2] * wa; pv[nt][3] = s[nt][3] * wb;
                    pm[0] = fmaxf(pm[0], fmaxf(fabsf(pv[nt][0]), fabsf(pv[nt][1])));
                    pm[1] = fmaxf(pm[1], fmaxf(fabsf(pv[nt][2]), fabsf(pv[nt][3])));
                }
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    pm[rh] = fmaxf(pm[rh], __shfl_xor_sync(0xffffffffu, pm[rh], 1));
                    pm[rh] = fmaxf(pm[rh], __shfl_xor_sync(0xffffffffu, pm[rh], 2));
                }
                // V scales are positive (max |v| / 127): p' >= 0.  Fixed point: X = p' / pm * FULL, FULL = 2^(8 PP) - 1
                constexpr float FULL = PP == 2 ? 65535.0f : 16777215.0f;
                const float inv0 = pm[0] > 0.0f ? FULL / pm[0] : 0.0f, inv1 = pm[1] > 0.0f ? FULL / pm[1] : 0.0f;
                const float sc0 = pm[0] / FULL, sc1 = pm[1] / FULL;
                uint32_t X[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = pv[nt][e] * (e < 2 ? inv0 : inv1);
                        X[nt][e] = min(__float2uint_rn(fmaxf(v, 0.0f)), (uint32_t) FULL);
                    }
                // A planes: a0 row g cells {nt0 e0,e1, nt1 e0,e1}, a1 row g+8 {nt0 e2,e3, nt1 e2,e3}, a2/a3 the same of nt2/nt3
                uint32_t A[PP][4];
#pragma unroll
                for (int pl = 0; pl < PP; ++pl) {
                    const int sh = 8 * pl;
                    A[pl][0] = pack4(X[0][0] >> sh, X[0][1] >> sh, X[1][0] >> sh, X[1][1] >> sh);
                    A[pl][1] = pack4(X[0][2] >> sh, X[0][3] >> sh, X[1][2] >> sh, X[1][3] >> sh);
                    A[pl][2] = pack4(X[2][0] >> sh, X[2][1] >> sh, X[3][0] >> sh, X[3][1] >> sh);
                    A[pl][3] = pack4(X[2][2] >> sh, X[2][3] >> sh, X[3][2] >> sh, X[3][3] >> sh);
                }
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = g * 64 + nt * 8 + gid;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&S.vt[d][4 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&S.vt[d][16 + 4 * tig]);
                    int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
                    mma_u8s8(c0, A[0], b0, b1);
                    mma_u8s8(c1, A[1], b0, b1);
                    float f[4];
                    if constexpr (PP == 2) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) f[e] = join_m(c1[e], c0[e]);
                    } else {
                        int c2[4] = {0, 0, 0, 0};
                        mma_u8s8(c2, A[2], b0, b1);
#pragma unroll
                        for (int e = 0; e < 4; ++e) f[e] = fmaf((float) c2[e], 65536.0f, join_m(c1[e], c0[e]));
                    }
                    o[g * 8 + nt][0] = fmaf(f[0], sc0, o[g * 8 + nt][0]);
                    o[g * 8 + nt][1] = fmaf(f[1], sc0, o[g * 8 + nt][1]);
                    o[g * 8 + nt][2] = fmaf(f[2], sc1, o[g * 8 + nt][2]);
                    o[g * 8 + nt][3] = fmaf(f[3], sc1, o[g * 8 + nt][3]);
                }
            }
            // (the next iteration's wait + sync orders these reads of rk[kb] / vt before their overwrite)
        }
        __syncthreads();
    }

#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        float l = lr[rh];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        const int j = rh ? j1 : j0, h = rh ? h1 : h0;
        if (q0 + j >= n_q) continue;
        float* out = attn + ((size_t) (q0 + j) * n_head + (size_t) kvh * GG + h) * HD;
#pragma unroll
        for (int nt = 0; nt < 32; ++nt)
            *reinterpret_cast<float2*>(out + nt * 8 + 2 * tig) = make_float2(o[nt][2 * rh] * inv, o[nt][2 * rh + 1] * inv);
    }
}
