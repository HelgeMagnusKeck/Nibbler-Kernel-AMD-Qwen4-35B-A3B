// drafts.h - how many tokens the next pass of the model checks, and whose they are: the draft layer's or a copy from the
// conversation. llama.cpp keeps its graph from one pass to the next only when both have the same size, and making a new
// one takes longer than a whole pass. So all passes have one size, filled up with tokens nobody means, and the size
// changes only when keeping it has cost more than the change does.
#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace qwen4_amd {

// The most tokens of a pass, of all requests together. Beyond them Vulkan's fast way to multiply a few columns ends: 9
// tokens take 70 ms, 8 take 23. Up to them every size gives the same scores to the bit, except a single token, which has
// a program of its own (tests/engine/passes.cpp).
inline constexpr int32_t kMostPass = 8;

// Milliseconds, measured on an RX 6900 XT (tests/engine/pieces.cpp). The rules need little more than their ratios.
constexpr double pass_ms(int32_t tokens) { return 10.3 + 1.52 * tokens; }
inline constexpr double kDraftPassMs = 2.0;    // a pass of the draft layer; every round has one
inline constexpr double kNewGraphMs = 17.0;    // what a pass takes longer behind one of another size

// What is known of one request's drafts: how often they were kept.
class Drafts {
public:
    struct Choice {
        bool copy = false;      // from the conversation; else from the draft layer
        int32_t count = 0;
        double tokens = 1;      // a round is expected to write
        double ms = 0;          // the drafts take, beyond the one pass of the draft layer every round has
    };
    // The best use of `size` tokens in the next pass, the request's next token included. `match`: how many tokens the
    // conversation's end has in common with the place a copy would go on from, 0: there is none. `copies`, `steps`: the
    // most a copy and the draft layer may give. `ms`: what the pass takes of the request's time.
    Choice choose(int32_t match, int32_t copies, int32_t steps, int32_t size, double ms) const;
    // What became of a round's drafts: `kept` of `offered`. `refused`: the next one was wrong, and not just never looked at.
    void learn(const Choice& choice, int32_t match, int32_t offered, int32_t kept, bool refused);

private:
    static constexpr int kClasses = 7;
    static int class_of(int32_t match);
    struct Count {
        double kept, refused;
        double rate() const { return kept / (kept + refused); }
        void add(double k, double r, double memory);
    };
    // The draft layer's by step: a later token depends on the ones before it.
    std::array<Count, kMostPass - 1> steps_{{{6, 2}, {4.4, 2}, {3.9, 2}, {3.5, 2}, {3.3, 2}, {3.1, 2}, {3, 2}}};
    // Copies by the length of the match: 1, 2, 3, 4 to 5, 6 to 8, 9 to 15, 16 and more.
    std::array<Count, kClasses> copies_{{{0.8, 3.2}, {1.4, 2.6}, {2, 2}, {2.4, 1.6}, {2.8, 1.2}, {3.2, 0.8}, {3.8, 0.2}}};
};

// How many tokens each request has in a pass.
class PassSize {
public:
    // What a round would write and take if each had so many tokens.
    struct Round {
        double tokens = 0, ms = 0;
        double per_token() const { return ms / tokens; }
    };
    // `rounds[i]` is for `least` + i tokens. `anew`: the next pass needs a new graph whatever its size.
    int32_t choose(std::span<const Round> rounds, int32_t least, bool anew);
    int32_t size() const { return size_; }

private:
    int32_t size_ = 0;                             // 0: none yet
    std::array<double, kMostPass + 1> lost_{};     // milliseconds, by keeping the size instead of having had this one
};

}  // namespace qwen4_amd
