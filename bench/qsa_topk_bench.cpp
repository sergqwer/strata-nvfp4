// bench/qsa_topk_bench.cpp - the prompt path's block top-k (qsa_block_topk) outside the engine, on one call's real scores
// dumped by the engine (STRATA_TK_DUMP=<file> STRATA_TK_DUMP_CALL=<n>), so ncu can profile its kernels.
//   qsa_topk_bench <dump> [iters=50]  -> us per call and an FNV hash of the ids
// (set the engine's dispatch env too, e.g. STRATA_TOPK_ACTIVE_ANY=1 STRATA_TOPK_SAMPLE=1 as nv_defaults does on sm_120)
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

using namespace strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: qsa_topk_bench <dump> [iters]\n"); return 2; }
    const int iters = argc > 2 ? std::atoi(argv[2]) : 50;
    FILE* f = std::fopen(argv[1], "rb");
    if (f == nullptr) { std::fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    int64_t h[4];
    QsaShapes s{};
    if (std::fread(h, sizeof h, 1, f) != 1 || std::fread(&s, sizeof s, 1, f) != 1) return 1;
    const int64_t nq = h[0], max_blocks = h[1], cap = h[2], active = h[3];
    std::vector<char> sc((size_t) nq * max_blocks * 4), st((size_t) nq * kStepCount * 4);
    if (std::fread(sc.data(), 1, sc.size(), f) != sc.size() || std::fread(st.data(), 1, st.size(), f) != st.size()) return 1;
    std::fclose(f);
    float* d_sc = nullptr;
    int32_t *d_st = nullptr, *d_ids = nullptr;
    ck(cudaMalloc(&d_sc, sc.size()), "malloc");
    ck(cudaMalloc(&d_st, st.size()), "malloc");
    ck(cudaMalloc(&d_ids, (size_t) nq * cap * 4), "malloc");
    ck(cudaMemcpy(d_sc, sc.data(), sc.size(), cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(d_st, st.data(), st.size(), cudaMemcpyHostToDevice), "up");
    ck(cudaMemset(d_ids, 0xff, (size_t) nq * cap * 4), "memset");
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream), "stream");
    qsa_block_topk(d_sc, d_st, nq, max_blocks, cap, s, d_ids, stream, active);
    ck(cudaStreamSynchronize(stream), "warmup");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < iters; ++i) qsa_block_topk(d_sc, d_st, nq, max_blocks, cap, s, d_ids, stream, active);
    cudaEventRecord(e1, stream);
    ck(cudaStreamSynchronize(stream), "run");
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    // [parts]: the scores rewritten (a D2D copy, as block_scores writes them) right before each top-k over nq / parts
    // queries; only the top-k time counted (does a smaller call read its scores from L2?)
    if (argc > 3) {
        const int parts = std::atoi(argv[3]);
        float* src = nullptr;
        ck(cudaMalloc(&src, sc.size()), "malloc src");
        ck(cudaMemcpy(src, d_sc, sc.size(), cudaMemcpyDeviceToDevice), "src");
        const int64_t per = (nq + parts - 1) / parts;
        std::vector<cudaEvent_t> ev(2 * (size_t) parts * iters);
        for (auto& e : ev) cudaEventCreate(&e);
        for (int it = 0; it < iters; ++it)
            for (int pi = 0; pi < parts; ++pi) {
                const int64_t q0 = pi * per, n = std::min(per, nq - q0);
                ck(cudaMemcpyAsync(d_sc + q0 * max_blocks, src + q0 * max_blocks, (size_t) n * max_blocks * 4, cudaMemcpyDeviceToDevice, stream), "cp");
                cudaEventRecord(ev[2 * ((size_t) it * parts + pi)], stream);
                qsa_block_topk(d_sc + q0 * max_blocks, d_st + q0 * kStepCount, n, max_blocks, cap, s, d_ids + q0 * cap, stream, active);
                cudaEventRecord(ev[2 * ((size_t) it * parts + pi) + 1], stream);
            }
        ck(cudaStreamSynchronize(stream), "split run");
        float tot = 0.0f;
        for (size_t k = 0; k < ev.size(); k += 2) { float m2 = 0.0f; cudaEventElapsedTime(&m2, ev[k], ev[k + 1]); tot += m2; }
        std::printf("split %d: top-k %.1f us per %lld queries (after a fresh write)\n", parts, 1000.0f * tot / iters, (long long) nq);
    }
    std::vector<uint32_t> o((size_t) nq * cap);
    ck(cudaMemcpy(o.data(), d_ids, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    uint64_t hash = 1469598103934665603ull;
    for (uint32_t v : o) { hash ^= v; hash *= 1099511628211ull; }
    std::printf("topk nq=%lld max_blocks=%lld active=%lld cap=%lld: %.1f us/call hash=%016llx\n", (long long) nq,
                (long long) max_blocks, (long long) active, (long long) cap, 1000.0f * ms / iters, (unsigned long long) hash);
    return 0;
}
