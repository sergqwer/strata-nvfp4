// bench/q4i_dense_bench.cpp - the verify window's dense Q4I products (iq_q4i_mmvq_subw, the engine's q4i_mmvq path) at
// Qwen4-35B-A3B's shapes, outside the engine (decode round 6: Nsight Compute must never profile the engine).  Random Q4I rows,
// NSETS weight copies in rotation (cold L2 as in a window), each shape x ncols captured as a graph of NSETS launches and
// replayed; prints us per launch, GB/s of weights and an FNV hash of the outputs (bitwise A/B between builds / switches).
//
//   q4i_dense_bench [reps=15] [only_shape_index]
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace K = strata::kernels;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 15;
    const int only = argc > 2 ? std::atoi(argv[2]) : -1;
    struct Shape { int n_out, n_in; const char* what; };
    const Shape shapes[] = {{512, 2048, "k/v, shared gate/up"}, {2048, 512, "shared down"}, {8192, 2048, "GDN qkv / QSA q"},
                            {4096, 2048, "GDN z"}, {2048, 4096, "GDN / QSA out"}};
    constexpr int NSETS = 24;
    std::mt19937 rng(11);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::printf("  shape            what                  ncols   us/launch   GB/s    hash\n");
    for (int si = 0; si < (int) (sizeof shapes / sizeof shapes[0]); ++si) {
        if (only >= 0 && si != only) continue;
        const Shape& sh = shapes[si];
        const size_t rb = (size_t) sh.n_in / 64 * 36, wb = (size_t) sh.n_out * rb;
        std::vector<uint8_t> w(wb);
        for (size_t r = 0; r < (size_t) sh.n_out; ++r)
            for (int b = 0; b < sh.n_in / 64; ++b) {
                uint8_t* blk = w.data() + r * rb + (size_t) b * 36;
                for (int i = 0; i < 4; ++i) blk[i] = (uint8_t) ((0x28 + rng() % 0x28) | ((rng() & 1) << 7));
                for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) rng();
            }
        std::vector<void*> dw(NSETS);
        for (auto& p : dw) { CK(cudaMalloc(&p, wb)); CK(cudaMemcpy(p, w.data(), wb, cudaMemcpyHostToDevice)); }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) 8 * sh.n_in), sc(sh.n_out);
        for (auto& v : x) v = nd(rng);
        for (auto& v : sc) v = 0.01f + 0.001f * (float) (rng() % 100);
        float *dx, *dsc, *dy;
        void* dxq;
        CK(cudaMalloc((void**) &dx, x.size() * 4));
        CK(cudaMalloc(&dxq, (size_t) 8 * sh.n_in / 32 * 36));
        CK(cudaMalloc((void**) &dsc, sc.size() * 4));
        CK(cudaMalloc((void**) &dy, (size_t) NSETS * 8 * sh.n_out * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
        K::quantize_q8_1_rows(dx, 8, sh.n_in, dxq, s);
        void* dxil = nullptr;
        CK(cudaMalloc(&dxil, K::native_q8_1_il_bytes(sh.n_in, 8)));
        for (int nc : {1, 4, 8})
        for (int il = 0; il < 1; ++il) {   // (an interleaved-input arm measured 1.0-2.2x slower: removed)
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            for (int k = 0; k < NSETS; ++k)
                if (!(K::iq_q4i_mmvq_subw(dw[(size_t) k], dxq, dy + (size_t) k * 8 * sh.n_out, sh.n_in, sh.n_out, nc, dsc, sh.n_out, s))) {
                    std::fprintf(stderr, "subw not taken\n");
                    return 1;
                }
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(gx, s));
            CK(cudaStreamSynchronize(s));
            std::vector<float> ms;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(e0, s);
                cudaGraphLaunch(gx, s);
                cudaEventRecord(e1, s);
                CK(cudaEventSynchronize(e1));
                float t = 0;
                cudaEventElapsedTime(&t, e0, e1);
                ms.push_back(t);
            }
            std::sort(ms.begin(), ms.end());
            const double us = 1000.0 * ms[ms.size() / 2] / NSETS;
            std::vector<float> y((size_t) nc * sh.n_out);
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            uint64_t h = 1469598103934665603ull;
            const uint8_t* b = (const uint8_t*) y.data();
            for (size_t i = 0; i < y.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
            std::printf("  %5d x %-5d    %-20s  %3d%s   %9.2f   %6.0f  %016llx\n", sh.n_out, sh.n_in, sh.what, nc, il ? "il" : "  ", us, (double) wb / (us * 1e3),
                        (unsigned long long) h);
            cudaGraphExecDestroy(gx);
            cudaGraphDestroy(g);
        }
        for (auto p : dw) cudaFree(p);
        cudaFree(dx); cudaFree(dxq); cudaFree(dsc); cudaFree(dy); cudaFree(dxil);
    }
    return 0;
}
