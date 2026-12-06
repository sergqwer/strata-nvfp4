// include/strata/spec/spec_controller.hpp - adaptive speculation window (STRATA_SPEC_ADAPT, opt-in, decode round 3).
//
// Ported from qwengine src/engine/speculation.{h,cpp} (Apache-2.0, github.com/satellitedown/qwengine; SpeculationController), the GPU-resident
// part only: no CPU expert tier terms (c, kappa) and no prompt-lookup source (the engine's own suffix proposal stays as it is).
//
// A round verifies T = 1 + k rows; the controller picks the k that maximizes expected committed tokens per second:
//   value(k) = (1 + sum_{i=1..k} prod_{j=1..i} a_j) / L(1 + k),   L(T) = D (1 + gamma T)
// a_j: the probability draft j is accepted given 1..j-1 were (per position; an observation moves it by 1/w_j, w_j starts at
// 10, stops at 50 and decays 1% (down to 5) per round that does not offer the position).  D follows the measured rounds
// (alpha 0.2 of the model's error), gamma by normalized LMS (rate 0.08, [0.01, 0.5]) from rounds whose width differs from
// the recent ones.  Probes (one draft more or fewer than the best, alternating) at least 32 and at most 128 decisions apart,
// spaced so they cost at most 0.4% of the expected throughput.  block_mode (qwengine's DFlash mode): only the full block or
// plain decode, no probes.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::spec {

class SpecController {
public:
    static constexpr int kMaxWidth = 8;
    static constexpr int kMaxDrafts = 7;
    static constexpr double kStartWeight = 10.0, kMaxWeight = 50.0, kMinWeight = 5.0, kWeightDecay = 0.99;
    static constexpr double kBaseAlpha = 0.2, kTokenShareRate = 0.08, kMinTokenShare = 0.01, kMaxTokenShare = 0.5;
    static constexpr int kProbeInterval = 32, kMaxProbeInterval = 128;
    static constexpr double kProbeBudget = 0.004;

    struct Decision { int k = 0; double value = 0.0; bool probe = false; };

    // dflash: qwengine's DFlash starting acceptances, else its MTP ones
    explicit SpecController(bool dflash) {
        accept_ = dflash ? std::array<double, kMaxDrafts>{0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68}
                         : std::array<double, kMaxDrafts>{0.7, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45};
        weight_.fill(kStartWeight);
    }

    double step_latency(int T) const { return base_ * (1.0 + gamma_ * (double) std::clamp(T, 1, kMaxWidth)); }
    double expected_tokens(int k) const {
        double tokens = 1.0, run = 1.0;
        for (int i = 0; i < std::clamp(k, 0, kMaxDrafts); ++i) tokens += (run *= accept_[(size_t) i]);
        return tokens;
    }
    double value(int k) const { return expected_tokens(k) / step_latency(1 + k); }

    // `avail`: the drafts the source can supply this round (0..7)
    Decision decide(int avail, bool block_mode) {
        const int kmax = std::clamp(avail, 0, kMaxDrafts);
        Decision best{0, 1.0 / step_latency(1), false};
        for (int k = 1; k <= kmax; ++k) {
            if (block_mode && k != kmax) continue;
            const double v = value(k);
            if (v > best.value * (1.0 + 1e-9)) best = {k, v, false};
        }
        if (!block_mode && kmax > 0 && ++since_probe_ >= kProbeInterval) {
            const int wider = best.k + 1 <= kmax ? best.k + 1 : 0;
            const int narrower = best.k - 1 >= 1 ? best.k - 1 : 0;
            const int k = probe_wider_ ? (wider ? wider : narrower) : (narrower ? narrower : wider);
            if (k > 0) {
                const double pv = value(k);
                const double lost = std::max(0.0, best.value - pv) * step_latency(1 + k) / (best.value * step_latency(1 + best.k));
                const double interval = std::min((double) kMaxProbeInterval, lost / kProbeBudget);
                if ((double) since_probe_ >= interval) {
                    probe_wider_ = k < best.k;
                    best = {k, pv, true};
                    since_probe_ = 0;
                    ++probes_;
                }
            }
        }
        ++decisions_[(size_t) std::clamp(best.k, 0, kMaxDrafts)];
        return best;
    }

    void record_step(int T, double seconds) {
        if (T < 1 || T > kMaxWidth || !(seconds > 0.0) || !std::isfinite(seconds)) return;
        const double t = (double) T;
        if (!measured_) {
            base_ = seconds / (1.0 + gamma_ * t);
            recent_width_ = t;
            measured_ = true;
            return;
        }
        const double error = seconds - base_ * (1.0 + gamma_ * t);
        const double dt = t - recent_width_;
        if (std::fabs(dt) >= 0.5)
            gamma_ = std::clamp(gamma_ + kTokenShareRate * error * dt / (base_ * (dt * dt + 0.25)), kMinTokenShare, kMaxTokenShare);
        base_ = std::max(1e-6, base_ + kBaseAlpha * error / (1.0 + gamma_ * t));
        recent_width_ += kBaseAlpha * (t - recent_width_);
    }
    // a round that verified `offered` drafts of which the first `accepted` matched (offered 0: a plain round)
    void record_outcome(int offered, int accepted) {
        if (offered > 0) {
            accepted = std::clamp(accepted, 0, offered);
            const int observed = std::min({offered, accepted + 1, kMaxDrafts});
            for (int i = 0; i < observed; ++i) {
                double& w = weight_[(size_t) i];
                w = std::min(kMaxWeight, w + 1.0);
                accept_[(size_t) i] += ((i < accepted ? 1.0 : 0.0) - accept_[(size_t) i]) / w;
            }
        }
        for (int i = std::max(offered, 0); i < kMaxDrafts; ++i) weight_[(size_t) i] = std::max(kMinWeight, weight_[(size_t) i] * kWeightDecay);
    }

    double base_seconds() const { return base_; }
    double token_share() const { return gamma_; }
    double acceptance(int pos) const { return accept_[(size_t) std::clamp(pos - 1, 0, kMaxDrafts - 1)]; }
    uint64_t decisions(int k) const { return decisions_[(size_t) std::clamp(k, 0, kMaxDrafts)]; }
    uint64_t probes() const { return probes_; }

private:
    double base_ = 0.0035, gamma_ = 0.06, recent_width_ = 1.0;
    bool measured_ = false;
    std::array<double, kMaxDrafts> accept_{};
    std::array<double, kMaxDrafts> weight_{};
    std::array<uint64_t, kMaxDrafts + 1> decisions_{};
    int since_probe_ = 0;
    bool probe_wider_ = false;
    uint64_t probes_ = 0;
};

}  // namespace strata::spec
