// src/models/mistral5/resid_dump.hpp - strata-nvfp4: STRATA_RESID_DUMP=FILE writes the residual streams after every layer for the
// last STRATA_RESID_DUMP_LAST rows (default 8) of each request, for finding a control vector's directions (tools/nano_mask).
// STRATA_RESID_DUMP_AFTER=TOKEN: instead one row a request, the mean over the rows after the first TOKEN (position: how many).
// One-card decode windows only: prompts of up to 320 tokens, `--spec 0`, `max_new` 1. Off: one branch a window.
//
// A record per row: int32 {'RDMP', request, position, token, layers, streams, n_embd, 0}, then f32 [layers][streams][n_embd].
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <vector>

namespace basalt::models::mistral5 {

class ResidDump {
public:
    static ResidDump& get() {
        static ResidDump d;
        return d;
    }
    bool on() const { return file_ != nullptr; }

    /// Before a window's body: room for `rows` rows of every layer.
    void begin(int layers, int streams, int embd) {
        L_ = layers, S_ = streams, E_ = embd;
    }
    /// The streams [rows][S][E] after `layer`, copied behind the kernels launched so far.
    void layer(int layer, const float* streams, int rows, cudaStream_t st) {
        const size_t one = (size_t) rows * S_ * E_;
        if (buf_n_ < one * L_) {
            if (buf_) cudaFreeHost(buf_);
            buf_n_ = one * L_;
            if (cudaMallocHost((void**) &buf_, buf_n_ * 4) != cudaSuccess) std::abort();
        }
        cudaMemcpyAsync(buf_ + one * layer, streams, one * 4, cudaMemcpyDeviceToHost, st);
    }
    /// After the body: the window's rows join the request's; a position not past the last one starts the next request.
    void end(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
        cudaStreamSynchronize(st);
        if (pos0 <= last_pos_) flush();
        const size_t row = (size_t) S_ * E_;
        if (after_ >= 0) {
            sum_.resize(row * L_);
            for (int r = 0; r < rows; ++r) {
                if (n_ >= 0) {
                    for (int l = 0; l < L_; ++l) {
                        const float* x = buf_ + ((size_t) l * rows + r) * row;
                        double* s = sum_.data() + (size_t) l * row;
                        for (size_t i = 0; i < row; ++i) s[i] += x[i];
                    }
                    ++n_;
                } else if (tokens[r] == after_) {
                    n_ = 0;
                    std::fill(sum_.begin(), sum_.end(), 0.0);
                }
            }
            last_pos_ = pos0 + rows - 1;
            return;
        }
        for (int r = std::max(0, rows - keep_); r < rows; ++r) {
            Row x{(int32_t) (pos0 + r), tokens[r], std::vector<float>(row * L_)};
            for (int l = 0; l < L_; ++l)
                std::copy_n(buf_ + ((size_t) l * rows + r) * row, row, x.v.data() + (size_t) l * row);
            rows_.push_back(std::move(x));
            if ((int) rows_.size() > keep_) rows_.pop_front();
        }
        last_pos_ = pos0 + rows - 1;
    }

private:
    struct Row {
        int32_t pos, token;
        std::vector<float> v;
    };
    ResidDump() {
        const char* p = std::getenv("STRATA_RESID_DUMP");
        if (!p || !*p) return;
        file_ = std::fopen(p, "ab");
        const char* k = std::getenv("STRATA_RESID_DUMP_LAST");
        if (k) keep_ = std::max(1, std::atoi(k));
        const char* a = std::getenv("STRATA_RESID_DUMP_AFTER");
        if (a && *a) after_ = std::atoi(a);
    }
    ~ResidDump() {
        if (!file_) return;
        flush();
        std::fclose(file_);
    }
    void flush() {
        if (after_ >= 0 && last_pos_ >= 0) {
            Row x{std::max(n_, 0), after_, std::vector<float>(sum_.size())};
            for (size_t i = 0; i < sum_.size(); ++i) x.v[i] = n_ > 0 ? (float) (sum_[i] / n_) : 0.0f;
            rows_.assign(1, std::move(x));
            n_ = -1;
        }
        for (const Row& x : rows_) {
            const int32_t h[8] = {0x504d4452, request_, x.pos, x.token, L_, S_, E_, 0};
            std::fwrite(h, 4, 8, file_);
            std::fwrite(x.v.data(), 4, x.v.size(), file_);
        }
        if (!rows_.empty()) ++request_;
        rows_.clear();
        std::fflush(file_);
    }

    std::FILE* file_ = nullptr;
    int keep_ = 8, request_ = 0, L_ = 0, S_ = 0, E_ = 0;
    int64_t last_pos_ = -1;
    int after_ = -1, n_ = -1;
    std::vector<double> sum_;
    float* buf_ = nullptr;
    size_t buf_n_ = 0;
    std::deque<Row> rows_;
};

}  // namespace basalt::models::mistral5
