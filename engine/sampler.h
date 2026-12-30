// sampler.h - from a row of scores to the next token: penalties, temperature, top-k, top-p, min-p and the draw, in the
// interface's order (docs/kernel-interface.md), and what the token's own probability was.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "sdk/api/kernel.h"

namespace qwen4_amd {

// The tokens allowed next: a list, or one bit per token; both empty: every token.
struct Allowed {
    std::span<const int32_t> list;
    std::span<const uint32_t> bits;
    bool all() const { return list.empty() && bits.empty(); }
};

class Sampler {
public:
    explicit Sampler(int32_t vocab);

    // The next token. `scores` are the model's, one per token, and are changed. `last`: the latest tokens, oldest first,
    // for the penalties; what is no token (a picture's content) does not count. `number`: which token of the reply this is; with the
    // same seed the same number draws the same way, so a draft or another request beside this one changes no reply.
    // -1: no token is allowed.
    int32_t choose(std::span<float> scores, const nibbler::Sampling& sampling, std::span<const int32_t> last, uint64_t number,
                   const Allowed& allowed = {});

    // The natural logarithms of the model's own probabilities: of all tokens the `count` likeliest, best first.
    // `scores` as the model gave them: call it before choose().
    void probabilities(std::span<const float> scores, int32_t count, std::vector<NibAlternative>& top);
    // The same for one token, after probabilities() with the same scores.
    float of(std::span<const float> scores, int32_t token) const { return scores[static_cast<size_t>(token)] - log_sum_; }

private:
    struct Candidate {
        float score;
        int32_t id;
    };
    // The best `count` of the scores into candidates_, in no order.
    void best(std::span<const float> scores, size_t count);

    std::vector<Candidate> candidates_;
    std::vector<double> weights_;
    std::vector<int32_t> counts_;     // per token: how often it is among the last ones; zeros between calls
    float log_sum_ = 0;
};

// A number in [0, 1) made of a seed and a count.
double drawn(uint64_t seed, uint64_t number);

}  // namespace qwen4_amd
