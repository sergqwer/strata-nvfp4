// src/kernels/cpu/q4i_cpu_parity.cpp - Q4I (ggml type 99, include/strata/quant/q4i.hpp) on the CPU, against a double-precision
// reference written from the format's definition: value = (code - 8) * e4m3_signed(d[s]) * global.
//
//   1. the scale decoders (q4i.hpp, ggml, strata::quant) on all 256 bytes, and every dequantizer on random blocks: exact
//   2. one row's dot against Q8_0 activations: ggml-cpu's vec_dot, strata::quant's generic / AVX / AVX2 dots and the pool's
//      256-bit rows (q4i_256_rows, 1-8 tokens) against the double sum of the same Q8_0 values; the AVX2 three bit-equal
//   3. one expert through the pool (native_fmt / native_quant_act / native_gu_rows / native_down_rows, the 16-byte tail
//      {s_gate, s_up, s_down}, signed scales and a negative global) against a double expert on the float activations
//
// Random codes, scale bytes of magnitude 2^-3 .. 2^2 (0x28..0x4F) with random signs (plus 0, 0x7F, 0xFF in part 1).
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/nvfp4_avx2.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/quant/q4i.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/isa.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace sq = strata::quant;
namespace kc = strata::kernels::cpu;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

// the definition, independent of q4i.hpp's bit trick: E4M3FN, bias 7, sign bit used, 0x7F / 0xFF read as 0
double ref_e4m3(uint8_t x) {
    const int m = x & 0x7F;
    if (m == 0x7F) return 0.0;
    const int e = m >> 3, man = m & 7;
    const double mag = e == 0 ? std::ldexp((double) man, -9) : std::ldexp(1.0 + man / 8.0, e - 7);
    return (x & 0x80) ? -mag : mag;
}
double ref_value(const uint8_t* blk, int i) {   // value i of a 36-byte block (NVFP4's order)
    const int s = i / 16, j = i % 16;
    const uint8_t b = blk[4 + 8 * s + (j & 7)];
    const int code = j < 8 ? (b & 15) : (b >> 4);
    return (code - 8) * ref_e4m3(blk[s]);
}

std::mt19937 rng(20261205);
uint8_t rnd_scale() {
    std::uniform_int_distribution<int> mag(0x28, 0x4F), sgn(0, 1);
    return (uint8_t) (mag(rng) | (sgn(rng) << 7));
}
std::vector<uint8_t> rnd_rows(int rows, int n) {
    std::vector<uint8_t> w((size_t) rows * n / 64 * 36);
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t b = 0; b < w.size() / 36; ++b) {
        for (int s = 0; s < 4; ++s) w[b * 36 + s] = rnd_scale();
        for (int j = 4; j < 36; ++j) w[b * 36 + j] = (uint8_t) byte(rng);
    }
    return w;
}
double ref_dot(const uint8_t* row, int n, const std::vector<double>& x) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += ref_value(row + (size_t) (i / 64) * 36, i % 64) * x[(size_t) i];
    return s;
}
std::vector<double> q8_0_values(const std::vector<uint8_t>& q, int n) {   // Q8_0 blocks back to values (fp16 d)
    std::vector<double> v((size_t) n);
    for (int b = 0; b < n / 32; ++b) {
        uint16_t h; std::memcpy(&h, &q[(size_t) b * 34], 2);
        const double d = ggml_fp16_to_fp32(h);
        for (int j = 0; j < 32; ++j) v[(size_t) b * 32 + j] = d * (int8_t) q[(size_t) b * 34 + 2 + j];
    }
    return v;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_cpu_init();
    std::printf("q4i_cpu_parity: ggml type %d = %s, block %lld values / %zu bytes\n", (int) GGML_TYPE_Q4I, ggml_type_name(GGML_TYPE_Q4I),
                (long long) ggml_blck_size(GGML_TYPE_Q4I), ggml_type_size(GGML_TYPE_Q4I));
    check(GGML_TYPE_Q4I == 99 && ggml_blck_size(GGML_TYPE_Q4I) == 64 && ggml_type_size(GGML_TYPE_Q4I) == 36, "ggml geometry");
    check(sq::type_info(99) && sq::type_info(99)->blck == 64 && sq::type_info(99)->bytes == 36, "strata::quant geometry");

    // ---- 1. decoders
    {
        int bad = 0;
        std::vector<uint8_t> blk(36);
        std::vector<float> g(64), q(64);
        for (int x = 0; x < 256; ++x) {
            const double want = ref_e4m3((uint8_t) x);
            bad += (double) sq::q4i_e4m3_to_f32((uint8_t) x) != want;
            // a block whose 16 values of sub-block 0 are all level +1 (code 9): each value is the scale itself
            std::memset(blk.data(), 0, 36);
            blk[0] = (uint8_t) x;
            for (int j = 0; j < 8; ++j) blk[4 + j] = 0x99;
            ggml_get_type_traits(GGML_TYPE_Q4I)->to_float(blk.data(), g.data(), 64);
            sq::dequant_row(sq::Type::Q4I, blk.data(), q.data(), 64);
            for (int j = 0; j < 16; ++j) bad += (double) g[(size_t) j] != want || (double) q[(size_t) j] != want;
        }
        std::printf("  scale decode, 256 bytes x (q4i.hpp, ggml, strata::quant): %d mismatches\n", bad);
        check(bad == 0, "scale decode");
        const int n = 64 * 1000;
        std::vector<uint8_t> w = rnd_rows(1, n);
        for (int b = 0; b < 8; ++b) w[(size_t) b * 36] = b == 0 ? 0x00 : b == 1 ? 0x7F : b == 2 ? 0xFF : b == 3 ? 0x80 : w[(size_t) b * 36];
        std::vector<float> a((size_t) n), c((size_t) n);
        ggml_get_type_traits(GGML_TYPE_Q4I)->to_float(w.data(), a.data(), n);
        sq::dequant_row(sq::Type::Q4I, w.data(), c.data(), n);
        int dbad = 0;
        for (int i = 0; i < n; ++i) {
            const double r = ref_value(w.data() + (size_t) (i / 64) * 36, i % 64);
            dbad += (double) a[(size_t) i] != r || (double) c[(size_t) i] != r || (double) sq::q4i_value(w.data() + (size_t) (i / 64) * 36, i % 64) != r;
        }
        std::printf("  dequantize, %d random values (ggml, strata::quant, q4i_value): %d mismatches\n", n, dbad);
        check(dbad == 0, "dequantize");
        // the reference quantizer: ggml's and q4i.hpp's agree byte for byte away from ties, and round-trip a coded row
        std::vector<float> xf((size_t) n);
        std::normal_distribution<float> nd(0.f, 0.02f);
        for (auto& v : xf) v = nd(rng);
        std::vector<uint8_t> qa((size_t) n / 64 * 36), qb(qa.size());
        ggml_quantize_chunk(GGML_TYPE_Q4I, xf.data(), qa.data(), 0, 1, n, nullptr);
        for (int b = 0; b < n / 64; ++b) sq::q4i_quantize_block(xf.data() + (size_t) b * 64, qb.data() + (size_t) b * 36);
        size_t diff = 0;
        for (size_t i = 0; i < qa.size(); ++i) diff += qa[i] != qb[i];
        std::vector<float> back((size_t) n);
        ggml_get_type_traits(GGML_TYPE_Q4I)->to_float(qa.data(), back.data(), n);
        double num = 0, den = 0;
        for (int i = 0; i < n; ++i) { num += (back[(size_t) i] - xf[(size_t) i]) * (back[(size_t) i] - xf[(size_t) i]); den += xf[(size_t) i] * xf[(size_t) i]; }
        std::printf("  reference quantizer: ggml vs q4i.hpp %zu of %zu bytes differ (ties), N(0, 0.02) round trip rel. RMS %.2f%%\n",
                    diff, qa.size(), 100 * std::sqrt(num / den));
        check(diff * 1000 < qa.size() && std::sqrt(num / den) < 0.12, "reference quantizer");
    }

    // ---- 2. dots against Q8_0
    {
        const ggml_type_traits_cpu* tq = ggml_get_type_traits_cpu(GGML_TYPE_Q4I);
        const ggml_type_traits_cpu* t8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        check(tq->vec_dot != nullptr && tq->vec_dot_type == GGML_TYPE_Q8_0, "ggml-cpu traits");
        const sq::DotKernel* kg = sq::dot_kernel(sq::Type::Q4I, sq::Arith::Generic);
        const sq::DotKernel* k1 = sq::dot_kernel(sq::Type::Q4I, sq::Arith::Avx);
        const sq::DotKernel* k2 = sq::dot_kernel(sq::Type::Q4I, sq::Arith::Avx2);
        check(kg && k1 && k2, "strata::quant Q4I dots registered");
        if (!kg || !k1 || !k2) { std::puts("RESULT: FAIL"); return 1; }
        std::printf("  strata::quant kernels: %s, %s, %s\n", kg ? kg->name : "-", k1 ? k1->name : "-", k2 ? k2->name : "-");
        for (const int n : {640, 2560, 4096}) {
            constexpr int rows = 64, NT = 8;
            const size_t rb = (size_t) n / 64 * 36;
            std::vector<uint8_t> w = rnd_rows(rows, n);
            std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>((size_t) n / 32 * 34));
            std::vector<std::vector<double>> xv(NT);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (int t = 0; t < NT; ++t) {
                std::vector<float> x((size_t) n);
                for (auto& v : x) v = nd(rng);
                t8->from_float(x.data(), act[(size_t) t].data(), n);
                xv[(size_t) t] = q8_0_values(act[(size_t) t], n);
            }
            std::vector<std::vector<float>> o256(NT, std::vector<float>(rows));
            const void* ap[NT];
            float* op[NT];
            for (int t = 0; t < NT; ++t) { ap[t] = act[(size_t) t].data(); op[t] = o256[(size_t) t].data(); }
            double worst[5] = {0, 0, 0, 0, 0};
            int neq = 0;
            for (int nt = 1; nt <= NT; ++nt) {
                if (kc::nvfp4_256_fits(n)) kc::q4i_256_rows(w.data(), rb, n, ap, nt, op, 0, rows, 1.f);
                for (int r = 0; r < rows; ++r)
                    for (int t = 0; t < nt; ++t) {
                        const uint8_t* row = w.data() + (size_t) r * rb;
                        const double ref = ref_dot(row, n, xv[(size_t) t]);
                        double scale = 0;   // the error's natural size: sum |w x|
                        for (int i = 0; i < n; ++i) scale += std::fabs(ref_value(row + (size_t) (i / 64) * 36, i % 64) * xv[(size_t) t][(size_t) i]);
                        float sg = 0, s0 = 0, s1 = 0, s2 = 0;
                        tq->vec_dot(n, &sg, 0, row, 0, act[(size_t) t].data(), 0, 1);
                        kg->fn(n, &s0, row, act[(size_t) t].data());
                        k1->fn(n, &s1, row, act[(size_t) t].data());
                        k2->fn(n, &s2, row, act[(size_t) t].data());
                        const float s3 = kc::nvfp4_256_fits(n) ? o256[(size_t) t][(size_t) r] : s2;
                        const double e[5] = {std::fabs(sg - ref) / scale, std::fabs(s0 - ref) / scale, std::fabs(s1 - ref) / scale,
                                             std::fabs(s2 - ref) / scale, std::fabs(s3 - ref) / scale};
                        for (int k = 0; k < 5; ++k) worst[k] = std::fmax(worst[k], e[k]);
                        // the AVX2 contract: ggml-cpu's vec_dot (built AVX2), strata::quant's avx2 dot and the pool's rows, bit for bit
                        neq += std::memcmp(&sg, &s2, 4) != 0 || std::memcmp(&s2, &s3, 4) != 0;
                    }
            }
            std::printf("  n %4d: max |err| / sum|w x| - ggml %.2e, generic %.2e, avx %.2e, avx2 %.2e, 256-bit rows %.2e; "
                        "AVX2 trio not bit-equal: %d\n", n, worst[0], worst[1], worst[2], worst[3], worst[4], neq);
            for (double v : worst) check(v < 1e-6, "dot vs double reference");
#if !defined(STRATA_TEST_GGML_WITHOUT_AVX2)
            check(neq == 0, "AVX2 dots bit-equal");
#endif
        }
    }

    // ---- 3. one expert through the CPU pool, the tail's scales applied (gate / up / down: 2560 / 640)
    {
        constexpr int N = 2560, FF = 640, T = 4;
        kc::NativeFmt f;
        std::string err;
        check(kc::native_fmt(99, 99, N, FF, f, err), err.c_str());
        check(f.tail_off == f.down_off + (size_t) N * f.d_row && f.bytes == f.tail_off + 16, "Q4I expert layout has the 16-byte tail");
        std::vector<uint8_t> blob(f.bytes);
        {
            std::vector<uint8_t> g = rnd_rows(FF, N), u = rnd_rows(FF, N), d = rnd_rows(N, FF);
            std::memcpy(blob.data(), g.data(), g.size());
            std::memcpy(blob.data() + f.up_off, u.data(), u.size());
            std::memcpy(blob.data() + f.down_off, d.data(), d.size());
            const float tail[4] = {3.1e-3f, 4.7e-3f, -2.3e-3f, 0.f};   // a negative s_down: Q4I globals may carry a sign
            std::memcpy(blob.data() + f.tail_off, tail, 16);
        }
        float tail[4];
        std::memcpy(tail, blob.data() + f.tail_off, 16);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<std::vector<float>> x(T, std::vector<float>(N));
        for (auto& r : x) for (auto& v : r) v = nd(rng);
        std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(f.act_bytes)), hq(T, std::vector<uint8_t>(f.h_bytes));
        std::vector<std::vector<float>> ff(T, std::vector<float>(FF)), out(T, std::vector<float>(N));
        const void* ap[T]; const void* hp[T]; float* fp[T]; float* opp[T];
        for (int t = 0; t < T; ++t) {
            kc::native_quant_act(f, x[(size_t) t].data(), act[(size_t) t].data());
            ap[t] = act[(size_t) t].data(); fp[t] = ff[(size_t) t].data();
        }
        kc::native_gu_rows(f, blob.data(), ap, T, fp, 0, FF);
        for (int t = 0; t < T; ++t) {
            kc::native_quant_h(f, ff[(size_t) t].data(), hq[(size_t) t].data());
            hp[t] = hq[(size_t) t].data(); opp[t] = out[(size_t) t].data();
        }
        kc::native_down_rows(f, blob.data(), hp, T, opp, 0, N);
        double num = 0, den = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> xd(x[(size_t) t].begin(), x[(size_t) t].end()), h(FF);
            for (int r = 0; r < FF; ++r) {
                const double g = tail[0] * ref_dot(blob.data() + (size_t) r * f.gu_row, N, xd);
                const double u = tail[1] * ref_dot(blob.data() + f.up_off + (size_t) r * f.gu_row, N, xd);
                h[(size_t) r] = g / (1 + std::exp(-g)) * u;
            }
            for (int r = 0; r < N; ++r) {
                const double y = tail[2] * ref_dot(blob.data() + f.down_off + (size_t) r * f.d_row, FF, h);
                num += (out[(size_t) t][(size_t) r] - y) * (out[(size_t) t][(size_t) r] - y);
                den += y * y;
            }
        }
        const double rel = std::sqrt(num / den);
        std::printf("  CPU pool expert (%d tokens, tail {%.3g, %.3g, %.3g}): rel. error %.3f%% (Q8_0 activations and hidden)\n",
                    T, tail[0], tail[1], tail[2], 100 * rel);
        check(rel < 0.03, "CPU pool expert");
    }
    std::printf("RESULT: %s\n", g_fail ? "FAIL" : "parity OK");
    return g_fail ? 1 : 0;
}
