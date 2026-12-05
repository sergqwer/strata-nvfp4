// src/kernels/q4i_gpu_parity.cpp - Q4I (ggml type 99, include/strata/quant/q4i.hpp) dense paths on the GPU, against a
// double-precision reference written from the format's definition: value = (code - 8) * e4m3_signed(d[s]) * global[row].
//
//   1. native_mmvq(99) - the decode / verify GEMV of dense projections and the output head (iq_kernels' Fmt<99> + the
//      registered global): no scale, one global, a per-row global (a merged projection), 1..8 columns, against the double
//      dot of the same q8_1 activations the GPU quantized
//   2. dequant_f32 / dequant_f16 / dequant_bf16 - the prompt path's GEMM weights, global folded per row, row slices too
//   3. iq_dequant_f16(99) - the expert FP16 prompt path's dequantizer (no global: the tails are applied by its caller)
//
// The expert decode kernels and the prompt MMQ run in nvfp4_expert_gpu_parity / mmq_nvfp4_parity with STRATA_TEST_TYPE=q4i.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/q4i.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}
double ref_e4m3(uint8_t x) {
    const int m = x & 0x7F;
    if (m == 0x7F) return 0.0;
    const int e = m >> 3, man = m & 7;
    const double mag = e == 0 ? std::ldexp((double) man, -9) : std::ldexp(1.0 + man / 8.0, e - 7);
    return (x & 0x80) ? -mag : mag;
}
double ref_value(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i / 64) * 36;
    const int s = (i % 64) / 16, j = i % 16;
    const uint8_t b = blk[4 + 8 * s + (j & 7)];
    const int code = j < 8 ? (b & 15) : (b >> 4);
    return (code - 8) * ref_e4m3(blk[s]);
}
std::mt19937 rng(77);
std::vector<uint8_t> rnd_rows(int rows, int n) {
    std::vector<uint8_t> w((size_t) rows * n / 64 * 36);
    std::uniform_int_distribution<int> byte(0, 255), mag(0x28, 0x4F), sgn(0, 1);
    for (size_t b = 0; b < w.size() / 36; ++b) {
        for (int s = 0; s < 4; ++s) w[b * 36 + s] = (uint8_t) (mag(rng) | (sgn(rng) << 7));
        for (int j = 4; j < 36; ++j) w[b * 36 + j] = (uint8_t) byte(rng);
    }
    return w;
}
float h2f(uint16_t h) { __half_raw r; r.x = h; return __half2float(__half(r)); }
float bf2f(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
}  // namespace

int main() {
    int dev = 0;
    cudaDeviceProp pr{};
    ck(cudaGetDeviceProperties(&pr, dev), "device");
    std::printf("q4i_gpu_parity: %s (cc %d.%d)\n", pr.name, pr.major, pr.minor);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    check(k::native_mmvq_supported(99), "native_mmvq_supported(99)");

    // ---- 1. GEMV: [n_out x n_in] Q4I, 1..8 columns
    for (const int n_in : {2560, 2048}) {
        const int n_out = n_in == 2560 ? 600 : 1000;   // (not multiples of the kernels' row tiles)
        const size_t rb = (size_t) n_in / 64 * 36;
        std::vector<uint8_t> w = rnd_rows(n_out, n_in);
        check(k::native_mmvq_weight_bytes(99, n_in, n_out) == w.size(), "native_mmvq_weight_bytes(99)");
        std::vector<float> rs((size_t) n_out);   // a per-row global: two blocks of rows with different globals, as qkv | z
        for (int r = 0; r < n_out; ++r) rs[(size_t) r] = r < n_out * 2 / 3 ? 2.9e-3f : -4.1e-3f;
        const float one_scale = 3.7e-3f;
        constexpr int MAXC = 8;
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) MAXC * n_in);
        for (auto& v : x) v = nd(rng);
        void *dw = nullptr, *dq = nullptr;
        float *dx = nullptr, *dy = nullptr;
        ck(cudaMalloc(&dw, w.size()), "w");
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        ck(cudaMalloc((void**) &dx, x.size() * 4), "x");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        ck(cudaMalloc(&dq, k::native_q8_1_bytes(n_in, MAXC)), "q");
        ck(cudaMalloc((void**) &dy, (size_t) MAXC * n_out * 4), "y");
        // the activations as the GPU quantized them (q8_1: half d, half sum, 32 int8), back on the host
        k::native_quantize_q8_1(dx, dq, n_in, MAXC, s);
        std::vector<uint8_t> q(k::native_q8_1_bytes(n_in, MAXC));
        ck(cudaMemcpyAsync(q.data(), dq, q.size(), cudaMemcpyDeviceToHost, s), "q back");
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<double> xq((size_t) MAXC * n_in);
        for (size_t b = 0; b < xq.size() / 32; ++b) {
            uint16_t h; std::memcpy(&h, &q[b * 36], 2);
            for (int j = 0; j < 32; ++j) xq[b * 32 + j] = (double) h2f(h) * (int8_t) q[b * 36 + 4 + j];
        }
        std::vector<double> ref((size_t) MAXC * n_out), mag((size_t) MAXC * n_out);
        for (int c = 0; c < MAXC; ++c)
            for (int r = 0; r < n_out; ++r) {
                double sum = 0, a = 0;
                for (int i = 0; i < n_in; ++i) {
                    const double t = ref_value(w.data() + (size_t) r * rb, i) * xq[(size_t) c * n_in + i];
                    sum += t; a += std::fabs(t);
                }
                ref[(size_t) c * n_out + r] = sum;
                mag[(size_t) c * n_out + r] = a;
            }
        for (int mode = 0; mode < 3; ++mode) {   // 0 no scale, 1 one global, 2 per row
            if (mode == 0) k::native_q4i_clear_scale(dw);
            if (mode == 1) check(k::native_q4i_set_scale(dw, &one_scale, 1), "set scale (1)");
            if (mode == 2) check(k::native_q4i_set_scale(dw, rs.data(), n_out), "set scale (n_out)");
            double worst = 0;
            for (int nc = 1; nc <= MAXC; ++nc) {
                ck(cudaMemsetAsync(dy, 0xFF, (size_t) MAXC * n_out * 4, s), "clear y");
                k::native_mmvq(99, dw, dq, dy, n_in, n_out, nc, s);
                std::vector<float> y((size_t) nc * n_out);
                ck(cudaMemcpyAsync(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost, s), "y back");
                ck(cudaStreamSynchronize(s), "sync");
                for (int c = 0; c < nc; ++c)
                    for (int r = 0; r < n_out; ++r) {
                        const double g = mode == 0 ? 1.0 : mode == 1 ? one_scale : rs[(size_t) r];
                        const double want = g * ref[(size_t) c * n_out + r];
                        const double e = std::fabs(y[(size_t) c * n_out + r] - want) / (std::fabs(g) * mag[(size_t) c * n_out + r]);
                        worst = std::isfinite(e) ? std::fmax(worst, e) : 1.0;
                    }
            }
            std::printf("  native_mmvq(99) n_in %d n_out %d, 1-8 columns, %s: max |err| / sum|w x| %.2e\n", n_in, n_out,
                        mode == 0 ? "no global" : mode == 1 ? "one global" : "per-row global", worst);
            check(worst < 1e-6, "native_mmvq(99)");
        }
        // ---- 2. the prompt path's dequantizers, global per row (registered above), whole and as row slices
        {
            std::vector<double> want((size_t) n_out * n_in);
            for (int r = 0; r < n_out; ++r)
                for (int i = 0; i < n_in; ++i) want[(size_t) r * n_in + i] = rs[(size_t) r] * ref_value(w.data() + (size_t) r * rb, i);
            float* df = nullptr;
            uint16_t* dh = nullptr;
            ck(cudaMalloc((void**) &df, want.size() * 4), "f");
            ck(cudaMalloc((void**) &dh, want.size() * 2), "h");
            std::vector<float> f(want.size());
            std::vector<uint16_t> h(want.size()), b(want.size());
            const int r0 = 123, nr = 200;   // a slice: the scale index is the matrix row, not the slice's
            k::dequant_f32(99, dw, 0, n_out, n_in, df, s);
            k::dequant_f32(99, dw, r0, nr, n_in, df + (size_t) r0 * n_in, s);   // over the same rows: must write the same values
            ck(cudaMemcpyAsync(f.data(), df, f.size() * 4, cudaMemcpyDeviceToHost, s), "f back");
            k::dequant_f16(99, dw, 0, n_out, n_in, dh, s);
            ck(cudaMemcpyAsync(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost, s), "h back");
            k::dequant_bf16(99, dw, 0, n_out, n_in, dh, s);
            ck(cudaMemcpyAsync(b.data(), dh, b.size() * 2, cudaMemcpyDeviceToHost, s), "b back");
            ck(cudaStreamSynchronize(s), "sync");
            double e32 = 0, e16 = 0, ebf = 0, amax = 0;
            for (size_t i = 0; i < want.size(); ++i) amax = std::fmax(amax, std::fabs(want[i]));
            for (size_t i = 0; i < want.size(); ++i) {
                const double wv = want[i];
                e32 = std::fmax(e32, std::fabs(f[i] - wv) / std::fmax(std::fabs(wv), 1e-30));
                e16 = std::fmax(e16, std::fabs(h2f(h[i]) - wv) / std::fmax(std::fabs(wv), amax * 1e-3));
                ebf = std::fmax(ebf, std::fabs(bf2f(b[i]) - wv) / std::fmax(std::fabs(wv), amax * 1e-3));
            }
            std::printf("  dequant (per-row global): f32 max rel %.2e, f16 %.2e, bf16 %.2e\n", e32, e16, ebf);
            check(e32 < 2e-7 && e16 < 1e-3 && ebf < 8e-3, "dequant_f32 / f16 / bf16");
            // ---- 3. the expert FP16 prompt path's dequantizer (no global)
            if (n_in == 2560) {
                const int64_t n = (int64_t) n_out * n_in;
                k::iq_dequant_f16(99, dw, n, dh, s, nullptr);
                ck(cudaMemcpyAsync(h.data(), dh, h.size() * 2, cudaMemcpyDeviceToHost, s), "h back");
                ck(cudaStreamSynchronize(s), "sync");
                double e = 0, am = 0;
                for (int64_t i = 0; i < n; ++i) am = std::fmax(am, std::fabs(ref_value(w.data() + (size_t) (i / n_in) * rb, (int) (i % n_in))));
                for (int64_t i = 0; i < n; ++i) {
                    const double wv = ref_value(w.data() + (size_t) (i / n_in) * rb, (int) (i % n_in));
                    e = std::fmax(e, std::fabs(h2f(h[(size_t) i]) - wv) / std::fmax(std::fabs(wv), am * 1e-3));
                }
                std::printf("  iq_dequant_f16(99) (expert prompt path, no global): max rel %.2e\n", e);
                check(e < 1e-3, "iq_dequant_f16(99)");
            }
            cudaFree(df);
            cudaFree(dh);
        }
        k::native_q4i_clear_scale(dw);
        cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy);
    }
    ck(cudaDeviceSynchronize(), "end");
    cudaStreamDestroy(s);
    std::printf("RESULT: %s\n", g_fail ? "FAIL" : "parity OK");
    return g_fail ? 1 : 0;
}
