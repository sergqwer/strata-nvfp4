// src/kernels/batch_attn_bench.cpp - this fork: the batch window's QSA attention launch (qsa_decode_attn_batch_rows) timed
// on synthetic int8 pools for 1..8 rows at a given context, against one qsa_decode_attn_batch call per row; outputs
// compared bitwise.  Usage: batch_attn_bench [ctx=400] [iters=200]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }
__global__ void __launch_bounds__(256) empty_kernel(const int* __restrict__ w, float* out) {
    __shared__ float sq[8][256];
    if (__ldg(w + blockIdx.z) <= (int) blockIdx.x * 64) { if (threadIdx.x < 8) out[blockIdx.x * 8 + threadIdx.x] = 0.f; return; }
    sq[threadIdx.x / 256][threadIdx.x] = 1.f;
    __syncthreads();
    out[threadIdx.x] = sq[0][threadIdx.x];
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 400;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t ctx_max = ctx + 64, pages = (ctx_max + PS - 1) / PS, prow = pages * NKV * PS;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::printf("geometry: heads %lld / kv %lld, head_dim %lld, page %lld; ctx %lld, cap %lld cells\n", (long long) NH,
                (long long) NKV, (long long) HD, (long long) PS, (long long) ctx, (long long) cap);
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int R = 8;
    k::QsaAttnPoolsRows pr;
    pr.n = R;
    std::vector<float> q((size_t) R * NH * HD);
    for (auto& x : q) x = nd(rng) * 2.0f;
    std::vector<int32_t> ids((size_t) R * cap, 0), steps((size_t) R * k::kStepCount, 0);
    for (int r = 0; r < R; ++r) {
        k::QsaAttnPools& pl = pr.p[r];
        std::vector<int8_t> kq((size_t) prow * HD), vq((size_t) prow * HD);
        std::vector<uint16_t> ks((size_t) prow * (HD / 64)), vs(ks.size());
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
        pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs);
        std::vector<int32_t> table(pages);
        for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
        pl.page_table = up(table);
        const int64_t nkv = ctx + 7 * r;
        const int64_t w = k::qsa_selection_width(nkv, s);
        for (int64_t c = 0; c < w; ++c) ids[(size_t) r * cap + c] = (int32_t) c;
        steps[(size_t) r * k::kStepCount + k::kStepPos] = (int32_t) (nkv - 1);
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) nkv;
        steps[(size_t) r * k::kStepCount + k::kStepNBid] = (int32_t) (nkv / s.idx_block);
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) w;
    }
    const float* d_q = up(q);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const int64_t scr = (int64_t) k::qsa_decode_attn_scratch_floats(cap, s);
    float *scratch = nullptr, *d_a = nullptr, *d_b = nullptr;
    ck(cudaMalloc(&scratch, (size_t) R * scr * 4), "malloc");
    ck(cudaMalloc(&d_a, (size_t) R * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_b, (size_t) R * NH * HD * 4), "malloc");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int rows : {1, 2, 4, 8}) {
        pr.n = rows;
        auto t_of = [&](auto&& fn) {
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            return 1000.0f * ms / (float) iters;
        };
        const float t_rows = t_of([&] { k::qsa_decode_attn_batch_rows(d_q, pr, d_ids, d_steps, cap, s, scratch, d_a, rows, st); });
        const float t_one = t_of([&] {
            for (int r = 0; r < rows; ++r)
                k::qsa_decode_attn_batch(d_q + (size_t) r * NH * HD, pr.p[r], d_ids + (size_t) r * cap, d_steps + (size_t) r * k::kStepCount,
                                         cap, s, scratch + (size_t) r * scr, d_b + (size_t) r * NH * HD, 1, st);
        });
        ck(cudaStreamSynchronize(st), "sync");
        std::vector<float> a((size_t) rows * NH * HD), b(a.size());
        ck(cudaMemcpy(a.data(), d_a, a.size() * 4, cudaMemcpyDeviceToHost), "dl");
        ck(cudaMemcpy(b.data(), d_b, b.size() * 4, cudaMemcpyDeviceToHost), "dl");
        std::printf("rows %d: one launch %7.2f us, per-row launches %7.2f us, %s\n", rows, t_rows, t_one,
                    std::memcmp(a.data(), b.data(), a.size() * 4) == 0 ? "bitwise" : "*** DIFFERS ***");
    }
    {   // 8 rows, only row 0 with cells: what an empty row costs
        std::vector<int32_t> st2 = steps;
        for (int r = 1; r < R; ++r) st2[(size_t) r * k::kStepCount + k::kStepWidth] = 0;
        ck(cudaMemcpy((void*) d_steps, st2.data(), st2.size() * 4, cudaMemcpyHostToDevice), "ul");
        pr.n = R;
        for (int i = 0; i < 10; ++i) k::qsa_decode_attn_batch_rows(d_q, pr, d_ids, d_steps, cap, s, scratch, d_a, R, st);
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i) k::qsa_decode_attn_batch_rows(d_q, pr, d_ids, d_steps, cap, s, scratch, d_a, R, st);
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("8 rows, 7 of them empty: %7.2f us\n", 1000.0f * ms / (float) iters);
        st2[k::kStepWidth] = 0;
        ck(cudaMemcpy((void*) d_steps, st2.data(), st2.size() * 4, cudaMemcpyHostToDevice), "ul");
        for (int rows : {1, 8}) {
            pr.n = rows;
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) k::qsa_decode_attn_batch_rows(d_q, pr, d_ids, d_steps, cap, s, scratch, d_a, rows, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "sync");
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("%d rows, all empty: %7.2f us\n", rows, 1000.0f * ms / (float) iters);
        }
        // a kernel that does nothing, for the launch floor
        cudaEventRecord(e0, st);
        for (int i = 0; i < iters; ++i) cudaMemsetAsync(d_a, 0, 4, st);
        cudaEventRecord(e1, st);
        ck(cudaEventSynchronize(e1), "sync");
        cudaEventElapsedTime(&ms, e0, e1);
        std::printf("memset 4 B: %7.2f us\n", 1000.0f * ms / (float) iters);
        int* dz = nullptr;
        ck(cudaMalloc(&dz, 64), "malloc");
        ck(cudaMemset(dz, 0, 64), "memset");
        for (int z : {1, 8}) {
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) empty_kernel<<<dim3(33, 2, z), 256, 0, st>>>(dz, d_a);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "sync");
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("empty kernel grid 33x2x%d: %7.2f us\n", z, 1000.0f * ms / (float) iters);
        }
    }
    return 0;
}
