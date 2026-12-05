// src/kernels/q4i_dense_subw_check.cpp - SUBW for dense Q4I matrices (iq_q4i_mmvq_subw) against iq_mmvq + native_scale_rows:
// random Q4I rows (finite signed E4M3 scales), random activations, n_in 512 / 1024 / 2048 / 4096, ncols 1..8, a per-row and a
// single global scale; every output compared bit for bit, then both timed (single column and 4 columns).
//
//     build/q4i_dense_subw_check
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;

int main() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 77;
    std::mt19937 rng(7);
    int fails = 0;
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int n_in : {512, 1024, 2048, 4096}) {
        const int n_out = 4099;
        const size_t rb = (size_t) n_in / 64 * 36;
        std::vector<uint8_t> w((size_t) n_out * rb);
        for (size_t r = 0; r < (size_t) n_out; ++r)
            for (int b = 0; b < n_in / 64; ++b) {
                uint8_t* blk = w.data() + r * rb + (size_t) b * 36;
                for (int i = 0; i < 4; ++i) blk[i] = (uint8_t) ((0x28 + rng() % 0x28) | ((rng() & 1) << 7));   // finite E4M3, either sign
                for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) rng();
            }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) 8 * n_in), sc(n_out);
        for (auto& v : x) v = nd(rng);
        for (auto& v : sc) v = 0.01f + 0.001f * (float) (rng() % 100);
        void *dw, *dx, *dxq;
        float *dsc, *dy0, *dy1;
        cudaMalloc(&dw, w.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) 8 * n_in / 32 * 36);
        cudaMalloc((void**) &dsc, sc.size() * 4);
        cudaMalloc((void**) &dy0, (size_t) 8 * n_out * 4);
        cudaMalloc((void**) &dy1, (size_t) 8 * n_out * 4);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
        K::quantize_q8_1_rows((const float*) dx, 8, n_in, dxq, s);
        for (int ns : {1, n_out}) {
            for (int nc = 1; nc <= 8; ++nc) {
                cudaMemsetAsync(dy0, 0xff, (size_t) 8 * n_out * 4, s);
                cudaMemsetAsync(dy1, 0xee, (size_t) 8 * n_out * 4, s);
                K::iq_mmvq(99, dw, dxq, dy0, n_in, n_out, nc, s);
                K::native_scale_rows(dy0, dsc, ns, n_out, nc, s);
                const bool took = K::iq_q4i_mmvq_subw(dw, dxq, dy1, n_in, n_out, nc, dsc, ns, s);
                std::vector<float> a((size_t) nc * n_out), b((size_t) nc * n_out);
                cudaMemcpyAsync(a.data(), dy0, a.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaMemcpyAsync(b.data(), dy1, b.size() * 4, cudaMemcpyDeviceToHost, s);
                cudaStreamSynchronize(s);
                size_t nd2 = 0;
                for (size_t i = 0; i < a.size(); ++i) nd2 += std::memcmp(&a[i], &b[i], 4) != 0;
                if (!took || nd2) { std::printf("n_in %d ncols %d n_scale %d: %s %zu differ\n", n_in, nc, ns, took ? "" : "NOT TAKEN", nd2); ++fails; }
            }
        }
        for (int nc : {1, 4}) {
            auto t = [&](bool sub) {
                float best = 1e30f;
                for (int rep = 0; rep < 5; ++rep) {
                    cudaEventRecord(e0, s);
                    for (int i = 0; i < 200; ++i) {
                        if (sub) K::iq_q4i_mmvq_subw(dw, dxq, dy1, n_in, n_out, nc, dsc, n_out, s);
                        else { K::iq_mmvq(99, dw, dxq, dy0, n_in, n_out, nc, s); K::native_scale_rows(dy0, dsc, n_out, n_out, nc, s); }
                    }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    best = ms < best ? ms : best;
                }
                return best * 1e3f / 200;
            };
            std::printf("n_in %4d x %d rows, ncols %d: mmvq+scale %6.2f us, subw %6.2f us\n", n_in, n_out, nc, t(false), t(true));
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dsc); cudaFree(dy0); cudaFree(dy1);
    }
    std::printf("q4i_dense_subw_check: %d failing\n", fails);
    return fails ? 1 : 0;
}
