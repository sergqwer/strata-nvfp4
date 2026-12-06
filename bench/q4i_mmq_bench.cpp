// bench/q4i_mmq_bench.cpp - the prompt path's Q4I expert product (moe_mmq Context::run, w_ptrs in place) on random
// weights, outside the engine: Nsight Compute can profile it (the engine's gated launches hang under ncu), and a build's
// kernel change is timed in seconds.  Prints the time per launch, TOPS and an FNV hash of the output (bitwise A/B).
//
//   q4i_mmq_bench [gu|down] [rows_per_expert=512] [experts=16] [iters=50] [skew]
//   skew: expert e gets R/4 .. 2R rows (a fixed pseudo-random spread, the launch grid from the largest)
//   gu: [1024 x 2048] per expert (gate|up), down: [2048 x 512] - Qwen4-35B-A3B's experts.
#include "strata/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const bool down = argc > 1 && std::strcmp(argv[1], "down") == 0;
    const int64_t R = argc > 2 ? std::atoll(argv[2]) : 512;
    const int n = argc > 3 ? std::atoi(argv[3]) : 16;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 50;
    const int64_t rows = down ? 2048 : 1024, cols = down ? 512 : 2048;   // weight rows (outputs), K
    const bool skew = argc > 5 && std::strcmp(argv[5], "skew") == 0;
    std::vector<int64_t> cnt(n, R);
    if (skew) { uint32_t h = 7; for (int e = 0; e < n; ++e) { h = h * 1664525u + 1013904223u; cnt[e] = R / 4 + (int64_t) ((h >> 8) % (uint32_t) (2 * R - R / 4 + 1)); } }
    int64_t total = 0, maxr = 0;
    for (int e = 0; e < n; ++e) { total += cnt[e]; maxr = cnt[e] > maxr ? cnt[e] : maxr; }
    const size_t blk = 36, bpr = (size_t) cols / 64, wbytes = (size_t) rows * bpr * blk;

    std::mt19937 rng(1234);
    std::vector<uint8_t> hw(wbytes * n);
    for (size_t b = 0; b < hw.size() / blk; ++b) {
        uint8_t* p = hw.data() + b * blk;
        for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (0x28 + rng() % 24);   // positive E4M3 scales ~ 2^-2 .. 2^0
        for (int q = 4; q < 36; ++q) p[q] = (uint8_t) rng();
    }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t) total * cols);
    for (auto& v : hx) v = nd(rng);
    std::vector<int32_t> hb(n + 1), hid(total);
    hb[0] = 0;
    for (int e = 0; e < n; ++e) hb[e + 1] = hb[e] + (int32_t) cnt[e];
    for (int64_t i = 0; i < total; ++i) hid[i] = (int32_t) i;

    uint8_t* dw = nullptr; float* dx = nullptr; void* dq = nullptr; int32_t *db = nullptr, *did = nullptr; float* dd = nullptr;
    CK(cudaMalloc(&dw, hw.size() + 4096));
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMalloc(&dq, (size_t) total * (cols + 512) * 2 + (1 << 20)));
    CK(cudaMalloc(&db, (n + 1) * 4));
    CK(cudaMalloc(&did, total * 4));
    CK(cudaMalloc(&dd, (size_t) total * rows * 4));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(dw + hw.size(), 0, 4096));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(did, hid.data(), total * 4, cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    const int kQ4I = 99;
    strata::prefill::mmq::quantize(dx, nullptr, dq, kQ4I, cols, cols, total, s);
    std::vector<const void*> wp(n);
    for (int e = 0; e < n; ++e) wp[e] = dw + (size_t) e * wbytes;

    strata::prefill::mmq::Context ctx;
    strata::prefill::mmq::Product p;
    p.w = dw; p.type = kQ4I; p.w_rows = rows; p.w_cols = cols; p.expert_bytes = wbytes; p.n = n;
    p.xq = dq; p.bounds = db; p.ids = did; p.total_rows = total; p.max_rows = maxr; p.dst = dd; p.ld_dst = rows;
    p.w_ptrs = wp.data();
    ctx.run(p, s);   // warm
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < iters; ++i) ctx.run(p, s);
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    std::vector<float> hd((size_t) total * rows);
    CK(cudaMemcpy(hd.data(), dd, hd.size() * 4, cudaMemcpyDeviceToHost));
    uint64_t h = 1469598103934665603ull;
    for (float v : hd) { uint32_t u; std::memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; }
    const double per = ms / iters, ops = 2.0 * (double) total * rows * cols;
    std::printf("%s R=%lld n=%d: %.1f us/launch, %.1f TOPS, out[0]=%.6g hash=%016llx\n", down ? "down" : "gu", (long long) R, n,
                per * 1e3, ops / (per * 1e-3) / 1e12, hd[0], (unsigned long long) h);
    return 0;
}
