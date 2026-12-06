// bench/qsa_tile_attn_bench.cpp - the prompt path's QSA tile attention (qsa_tile_attn) outside the engine, on one call's
// real inputs dumped by the engine (STRATA_TA_DUMP=<file> STRATA_TA_DUMP_CALL=<n>), so ncu can profile it.
//   qsa_tile_attn_bench <dump> [iters=20]  -> us per call and an FNV hash of the output
#include "strata/kernels/qsa_tile_attn.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
template <typename T> static T* up(FILE* f, size_t bytes) {
    std::vector<char> h(bytes);
    if (std::fread(h.data(), 1, bytes, f) != bytes) { std::fprintf(stderr, "short dump\n"); std::exit(1); }
    void* d = nullptr;
    ck(cudaMalloc(&d, bytes ? bytes : 1), "cudaMalloc");
    ck(cudaMemcpy(d, h.data(), bytes, cudaMemcpyHostToDevice), "upload");
    return (T*) d;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: qsa_tile_attn_bench <dump> [iters]\n"); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
    FILE* f = std::fopen(argv[1], "rb");
    if (f == nullptr) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    int64_t h[8];
    if (std::fread(h, sizeof h, 1, f) != 1) return 1;
    const int64_t n_q = h[0], cap = h[1], npt = h[6], np = h[7];
    QsaShapes s{};
    s.n_head = h[2]; s.n_head_kv = h[3]; s.head_dim = h[4]; s.page_size = h[5];
    const size_t page_b = (size_t) s.n_head_kv * s.page_size * s.head_dim, page_s = (size_t) s.n_head_kv * s.page_size * (s.head_dim / 64);
    const float* q = up<float>(f, (size_t) n_q * s.n_head * s.head_dim * 4);
    const int32_t* ids = up<int32_t>(f, (size_t) n_q * cap * 4);
    const int32_t* steps = up<int32_t>(f, (size_t) n_q * 4 * 4);
    QsaAttnPools p{};
    p.page_table = up<int32_t>(f, (size_t) npt * 4);
    p.k_q = up<int8_t>(f, np * page_b);
    p.v_q = up<int8_t>(f, np * page_b);
    p.k_scale = up<uint16_t>(f, np * page_s * 2);
    p.v_scale = up<uint16_t>(f, np * page_s * 2);
    std::fclose(f);
    float* attn = nullptr;
    const size_t out_n = (size_t) n_q * s.n_head * s.head_dim;
    ck(cudaMalloc(&attn, out_n * 4), "cudaMalloc out");
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    if (!qsa_tile_attn(q, p, ids, steps, cap, s, attn, n_q, st)) { std::fprintf(stderr, "qsa_tile_attn did not apply\n"); return 1; }
    ck(cudaStreamSynchronize(st), "warmup");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int i = 0; i < iters; ++i) qsa_tile_attn(q, p, ids, steps, cap, s, attn, n_q, st);
    cudaEventRecord(e1, st);
    ck(cudaStreamSynchronize(st), "run");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::vector<uint32_t> o(out_n);
    ck(cudaMemcpy(o.data(), attn, out_n * 4, cudaMemcpyDeviceToHost), "download");
    uint64_t hash = 1469598103934665603ull;
    for (uint32_t v : o) { hash ^= v; hash *= 1099511628211ull; }
    std::printf("tile_attn n_q=%lld cap=%lld pages=%lld: %.1f us/call hash=%016llx\n", (long long) n_q, (long long) cap,
                (long long) np, 1000.0f * ms / iters, (unsigned long long) hash);
    return 0;
}
