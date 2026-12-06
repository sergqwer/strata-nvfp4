// bench/gdn_prefill_bench.cpp - one GDN layer of the prompt path (gdn_gates, gdn_conv, gdn_recurrence) on the compiled
// geometry with synthetic inputs, so ncu can profile its kernels outside the engine.
//   gdn_prefill_bench [T=16384] [iters=10]  -> us per layer and an FNV hash of y16 and the state
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::prefill;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
static uint64_t rs = 12345;
static float uni() { rs = rs * 6364136223846793005ULL + 1442695040888963407ULL; return (float) ((rs >> 40) * (1.0 / 16777216.0)); }
template <typename T> static T* dev(size_t n, float lo, float hi) {
    std::vector<float> h(n);
    for (auto& v : h) v = lo + (hi - lo) * uni();
    float* d = nullptr;
    ck(cudaMalloc(&d, n * 4), "malloc");
    ck(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice), "up");
    return (T*) d;
}

int main(int argc, char** argv) {
    const int64_t T = argc > 1 ? std::atoll(argv[1]) : 16384;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 10;
    const auto& g = strata::core::kCompiledGeometry;
    const int64_t S = g.ssm_state_size, HK = g.ssm_k_heads, HV = g.ssm_v_heads, C = 2 * S * HK + S * HV, V = S * HV;
    float* ab = dev<float>((size_t) T * 2 * HV, -1.0f, 1.0f);
    float* dt = dev<float>((size_t) HV, -1.0f, 0.0f);
    float* sa = dev<float>((size_t) HV, -1.0f, -0.05f);
    float* gate = dev<float>((size_t) T * HV, 0, 0);
    float* beta = dev<float>((size_t) T * HV, 0, 0);
    float* hist0 = dev<float>((size_t) C * 3, -0.5f, 0.5f);
    float* hist = dev<float>((size_t) C * 3, 0, 0);
    float* qkv = dev<float>((size_t) T * C, -1.0f, 1.0f);
    float* cw = dev<float>((size_t) C * 4, -0.5f, 0.5f);
    float* h = dev<float>((size_t) T * C, 0, 0);
    float* st0 = dev<float>((size_t) HV * S * S, -0.01f, 0.01f);
    float* st = dev<float>((size_t) HV * S * S, 0, 0);
    float* z = dev<float>((size_t) T * V, -1.0f, 1.0f);
    float* gamma = dev<float>((size_t) S, 0.5f, 1.5f);
    float* y = dev<float>((size_t) T * V, 0, 0);
    uint16_t* y16 = nullptr;
    ck(cudaMalloc(&y16, (size_t) T * V * 2), "malloc");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    auto layer = [&] {
        cudaMemcpyAsync(hist, hist0, (size_t) C * 3 * 4, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(st, st0, (size_t) HV * S * S * 4, cudaMemcpyDeviceToDevice, s);
        gdn_gates(ab, dt, sa, gate, beta, T, s);
        gdn_conv(hist, qkv, cw, h, T, 1e-6f, s);
        gdn_recurrence(st, h, gate, beta, z, gamma, 1e-6f, y, y16, T, s);
    };
    layer();
    ck(cudaStreamSynchronize(s), "warmup");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int i = 0; i < iters; ++i) layer();
    cudaEventRecord(e1, s);
    ck(cudaStreamSynchronize(s), "run");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::vector<uint16_t> o((size_t) T * V);
    std::vector<uint32_t> so((size_t) HV * S * S);
    ck(cudaMemcpy(o.data(), y16, o.size() * 2, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(so.data(), st, so.size() * 4, cudaMemcpyDeviceToHost), "down");
    uint64_t hash = 1469598103934665603ull;
    for (uint16_t v : o) { hash ^= v; hash *= 1099511628211ull; }
    for (uint32_t v : so) { hash ^= v; hash *= 1099511628211ull; }
    std::printf("gdn layer T=%lld (S %lld, HK %lld, HV %lld): %.1f us/layer hash=%016llx\n", (long long) T, (long long) S,
                (long long) HK, (long long) HV, 1000.0f * ms / iters, (unsigned long long) hash);
    return 0;
}
