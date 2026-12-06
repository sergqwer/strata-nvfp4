// src/kernels/q4i_batch_bench.cpp - this fork: the dense Q4I projections of a c=8 batch window (8 columns), timed
// inside a CUDA graph (GPU time, no launch overhead), and the gate+up pair launch against its two calls, bit for bit.
//
//     build/q4i_batch_bench [reps]
// Shapes (n_in x n_out): the 512-row and 8192-row projections at n_embd 2048, 4096 -> 2048, 2048 -> 4096, 512 -> 2048.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {
std::mt19937 rng(11);
void* q4i_matrix(int n_in, int n_out) {
    const size_t rb = (size_t) n_in / 64 * 36;
    std::vector<uint8_t> w((size_t) n_out * rb);
    for (size_t r = 0; r < (size_t) n_out; ++r)
        for (int b = 0; b < n_in / 64; ++b) {
            uint8_t* blk = w.data() + r * rb + (size_t) b * 36;
            for (int i = 0; i < 4; ++i) blk[i] = (uint8_t) ((0x28 + rng() % 0x28) | ((rng() & 1) << 7));
            for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) rng();
        }
    void* d = nullptr;
    cudaMalloc(&d, w.size());
    cudaMemcpy(d, w.data(), w.size(), cudaMemcpyHostToDevice);
    return d;
}
}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 50;
    const int NC = 8;
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    // a ring of distinct matrices per shape, so a timed launch does not read the previous one's bytes from L2
    const int RING = 16;
    struct Shape { int n_in, n_out; };
    const Shape shapes[] = {{2048, 512}, {2048, 8192}, {4096, 2048}, {2048, 4096}, {512, 2048}};
    std::vector<float> sc(8192, 0.02f);
    float* dsc;
    cudaMalloc((void**) &dsc, sc.size() * 4);
    cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NC * 4096);
    for (auto& v : x) v = nd(rng);
    void *dx, *dxq;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dxq, (size_t) NC * 4096 / 32 * 36);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    float *y1, *y2, *y3, *y4;
    cudaMalloc((void**) &y1, (size_t) NC * 8192 * 4);
    cudaMalloc((void**) &y2, (size_t) NC * 8192 * 4);
    cudaMalloc((void**) &y3, (size_t) NC * 8192 * 4);
    cudaMalloc((void**) &y4, (size_t) NC * 8192 * 4);
    int fails = 0;
    auto graph_us = [&](auto body) {   // body(i) enqueues one launch; reps of them in one graph, the best of 5 replays
        cudaGraph_t g;
        cudaGraphExec_t ge;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
        for (int i = 0; i < reps; ++i) body(i);
        cudaStreamEndCapture(s, &g);
        cudaGraphInstantiate(&ge, g, 0);
        cudaGraphLaunch(ge, s);
        float best = 1e30f;
        for (int r = 0; r < 5; ++r) {
            cudaEventRecord(e0, s);
            cudaGraphLaunch(ge, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            best = ms < best ? ms : best;
        }
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        return best * 1e3f / reps;
    };
    for (const Shape& sh : shapes) {
      for (int var = 0; var < 4; ++var) {
        K::iq_q4i_set_subw_variant(var);
        K::quantize_q8_1_rows((const float*) dx, NC, sh.n_in, dxq, s);
        std::vector<void*> wa(RING), wb(RING);
        for (int i = 0; i < RING; ++i) { wa[i] = q4i_matrix(sh.n_in, sh.n_out); wb[i] = q4i_matrix(sh.n_in, sh.n_out); }
        const double bytes = (double) sh.n_out * sh.n_in / 64 * 36;
        // each variant's rows against variant 0's, bit for bit
        std::vector<float> ref((size_t) NC * sh.n_out), got(ref.size());
        K::iq_q4i_set_subw_variant(0);
        K::iq_q4i_mmvq_subw(wa[0], dxq, y1, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s);
        cudaMemcpyAsync(ref.data(), y1, ref.size() * 4, cudaMemcpyDeviceToHost, s);
        K::iq_q4i_set_subw_variant(var);
        cudaMemsetAsync(y1, 0xee, ref.size() * 4, s);
        K::iq_q4i_mmvq_subw(wa[0], dxq, y1, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s);
        cudaMemcpyAsync(got.data(), y1, got.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        const bool var_same = std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0;
        fails += var_same ? 0 : 1;
        const float one = graph_us([&](int i) { K::iq_q4i_mmvq_subw(wa[i % RING], dxq, y1, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s); });
        const float two = graph_us([&](int i) {
            K::iq_q4i_mmvq_subw(wa[i % RING], dxq, y1, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s);
            K::iq_q4i_mmvq_subw(wb[i % RING], dxq, y2, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s);
        });
        const float pair = graph_us([&](int i) {
            K::iq_q4i_mmvq_subw_pair(wa[i % RING], wb[i % RING], dxq, y3, y4, sh.n_in, sh.n_out, NC, dsc, sh.n_out, dsc, sh.n_out, s);
        });
        // the pair's outputs against the two calls', bit for bit
        cudaMemsetAsync(y1, 0xff, (size_t) NC * sh.n_out * 4, s);
        cudaMemsetAsync(y3, 0xee, (size_t) NC * sh.n_out * 4, s);
        cudaMemsetAsync(y2, 0xff, (size_t) NC * sh.n_out * 4, s);
        cudaMemsetAsync(y4, 0xee, (size_t) NC * sh.n_out * 4, s);
        K::iq_q4i_mmvq_subw(wa[0], dxq, y1, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s);
        K::iq_q4i_mmvq_subw(wb[0], dxq, y2, sh.n_in, sh.n_out, NC, dsc, sh.n_out, s);
        const bool took = K::iq_q4i_mmvq_subw_pair(wa[0], wb[0], dxq, y3, y4, sh.n_in, sh.n_out, NC, dsc, sh.n_out, dsc, sh.n_out, s);
        std::vector<float> a((size_t) NC * sh.n_out), b(a.size()), c(a.size()), d(a.size());
        cudaMemcpyAsync(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(c.data(), y3, c.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(d.data(), y4, d.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        const bool same = took && std::memcmp(a.data(), c.data(), a.size() * 4) == 0 && std::memcmp(b.data(), d.data(), b.size() * 4) == 0;
        fails += same ? 0 : 1;
        std::printf("var %d %5d x %5d nc %d: one %6.2f us (%5.0f GB/s) | two %6.2f us | pair %6.2f us (%5.0f GB/s) | pair %s, var %s\n", var,
                    sh.n_in, sh.n_out, NC, one, bytes / one / 1e3, two, pair, 2 * bytes / pair / 1e3, same ? "bitwise equal" : "DIFFERS",
                    var_same ? "bitwise equal" : "DIFFERS");
        for (int i = 0; i < RING; ++i) { cudaFree(wa[i]); cudaFree(wb[i]); }
      }
    }
    const cudaError_t e = cudaGetLastError();
    std::printf("q4i_batch_bench: %d failing (%s)\n", fails, cudaGetErrorString(e));
    return fails || e != cudaSuccess ? 1 : 0;
}
