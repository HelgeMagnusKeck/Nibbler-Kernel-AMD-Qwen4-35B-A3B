// parts_tests.cpp - the engine's parts that need neither a GPU nor a model: choosing a token, held against a slow and plain
// version of the same rules; what ends or steers a reply; the places of pictures; copies from the conversation, held
// against a search of everything; the choice of drafts, in a simulated conversation; where a request can go on.
#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <random>
#include <set>

#include "engine/conversations.h"
#include "engine/drafts.h"
#include "engine/lookup.h"
#include "engine/reply.h"
#include "engine/sampler.h"
#include "tests/engine/check.h"

using namespace qwen4_amd;
using nibbler::FinishReason;
using nibbler::GrammarStart;
using nibbler::Sampling;

namespace {

using V = std::vector<int32_t>;

// ---- the sampler -----------------------------------------------------------------------------------------------------

// The interface's rules word by word, with everything sorted.
int32_t plainly(std::vector<float> x, const Sampling& s, const V& last, uint64_t number, const std::set<int32_t>* allowed) {
    std::map<int32_t, int> c;
    for (size_t i = last.size() - std::min(last.size(), static_cast<size_t>(std::max(0, s.last_n))); i < last.size(); ++i)
        if (last[i] >= 0 && last[i] < std::ssize(x)) ++c[last[i]];
    for (const auto& [id, n] : c) {
        float& v = x[static_cast<size_t>(id)];
        v = v > 0 ? v / s.repetition : v * s.repetition;
        v -= s.presence + s.frequency * static_cast<float>(n);
    }
    V ids;
    for (int32_t i = 0; i < std::ssize(x); ++i)
        if (!allowed || allowed->contains(i)) ids.push_back(i);
    if (ids.empty()) return -1;
    std::ranges::stable_sort(ids, [&](int32_t a, int32_t b) { return x[static_cast<size_t>(a)] > x[static_cast<size_t>(b)]; });
    if (s.temperature <= 0) return ids[0];
    if (s.top_k > 0 && std::ssize(ids) > s.top_k) ids.resize(static_cast<size_t>(s.top_k));
    std::vector<double> p;
    for (const int32_t id : ids)
        p.push_back(std::exp((static_cast<double>(x[static_cast<size_t>(id)]) - static_cast<double>(x[static_cast<size_t>(ids[0])])) /
                             static_cast<double>(s.temperature)));
    const double all = std::accumulate(p.begin(), p.end(), 0.0);
    size_t n = 0;
    for (double kept = 0; n < p.size() && (n == 0 || (kept < static_cast<double>(s.top_p) * all && p[n] >= static_cast<double>(s.min_p))); ++n)
        kept += p[n];
    double at = drawn(s.seed, number) * std::accumulate(p.begin(), p.begin() + static_cast<ptrdiff_t>(n), 0.0);
    for (size_t i = 0; i < n; ++i)
        if ((at -= p[i]) < 0) return ids[i];
    return ids[n - 1];
}

void sampler() {
    std::mt19937 random(7);
    constexpr int32_t kVocab = 1000;
    Sampler ours(kVocab);
    int same = 0, all = 0;
    for (int round = 0; round < 4000; ++round) {
        std::vector<float> x(kVocab);
        std::normal_distribution<float> normal(0, round % 3 ? 3.0f : 0.5f);
        for (float& v : x) v = normal(random);
        const auto one_of = [&](std::initializer_list<float> of) { return of.begin()[random() % of.size()]; };
        Sampling s;
        s.temperature = one_of({0, 0.3f, 1, 1.7f}), s.top_p = one_of({1, 0.95f, 0.5f, 0.01f}), s.min_p = one_of({0, 0.05f, 0.5f});
        s.top_k = static_cast<int32_t>(one_of({0, 1, 20, 999, 5000}));
        s.repetition = one_of({1, 1.3f}), s.presence = one_of({0, 0.6f, -0.5f}), s.frequency = one_of({0, 0.4f});
        s.last_n = static_cast<int32_t>(one_of({0, 5, 64, 1000})), s.seed = random();
        V last(random() % 100);
        for (int32_t& id : last) id = random() % 9 ? static_cast<int32_t>(random() % 40) : 0x40000005;   // a picture's key
        std::set<int32_t> some;
        for (size_t i = random() % 60; i > 0; --i) some.insert(static_cast<int32_t>(random() % kVocab));
        const V list(some.begin(), some.end());
        std::vector<uint32_t> bits((kVocab + 31) / 32);
        for (const int32_t id : some) bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
        const int kind = some.empty() ? 0 : static_cast<int>(random() % 3);
        const int32_t want = plainly(x, s, last, static_cast<uint64_t>(round), kind ? &some : nullptr);
        Allowed allowed;
        if (kind == 1) allowed.list = list;
        if (kind == 2) allowed.bits = bits;
        const int32_t got = ours.choose(x, s, last, static_cast<uint64_t>(round), allowed);
        ++all, same += got == want;
    }
    check(same == all, std::format("{} of {} choices are those of the plain version", same, all));

    std::vector<float> x(kVocab, 0.0f);
    const std::vector<uint32_t> none((kVocab + 31) / 32);
    check(ours.choose(x, {}, {}, 0, {.list = {}, .bits = none}) == -1, "no token is allowed");
    int low = 0;
    double sum = 0;
    for (uint64_t i = 0; i < 100000; ++i) {
        const double d = drawn(42, i);
        sum += d, low += d < 0.1;
        if (d < 0 || d >= 1) check(false, "a number outside [0, 1)");
    }
    check(std::abs(sum / 1e5 - 0.5) < 0.005 && std::abs(low / 1e5 - 0.1) < 0.005, "the draw is even");
    check(drawn(1, 5) != drawn(2, 5) && drawn(1, 5) == drawn(1, 5), "a seed repeats, another one differs");

    std::normal_distribution<float> normal(0, 4);
    for (float& v : x) v = normal(random);
    double total = 0;
    for (const float v : x) total += std::exp(static_cast<double>(v));
    std::vector<NibAlternative> top;
    ours.probabilities(x, 5, top);
    const int32_t first = static_cast<int32_t>(std::ranges::max_element(x) - x.begin());
    const auto log_of = [&](int32_t id) { return static_cast<float>(static_cast<double>(x[static_cast<size_t>(id)]) - std::log(total)); };
    bool right = top.size() == 5 && top[0].id == first;
    for (size_t i = 0; i < top.size(); ++i)
        right &= std::abs(top[i].logprob - log_of(top[i].id)) < 1e-4f && (i == 0 || top[i].logprob <= top[i - 1].logprob);
    check(right && std::abs(ours.of(x, 17) - log_of(17)) < 1e-4f, "the logarithms of the probabilities");
}

// ---- the reply -------------------------------------------------------------------------------------------------------

constexpr int32_t kVocabulary = 248320;

// Allows exactly one text, a token at a time.
class OneText final : public nibbler::Grammar {
public:
    explicit OneText(V text, bool long_list = false) : text_(std::move(text)), long_(long_list) {}
    std::unique_ptr<nibbler::GrammarState> start() const override { return std::make_unique<State>(*this); }

private:
    struct State final : nibbler::GrammarState {
        explicit State(const OneText& g) : of(g) {}
        bool accept(int32_t id) override { return at < of.text_.size() && of.text_[at] == id ? ++at, true : false; }
        void rollback(int32_t n) override { at -= static_cast<size_t>(n); }
        int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t) override {
            if (at >= of.text_.size()) return 0;
            const int32_t id = of.text_[at];
            if (!of.long_) return list.assign({id}), 1;
            std::ranges::fill(bits, 0u);
            bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
            return -1;
        }
        bool done() const override { return at == of.text_.size(); }
        const OneText& of;
        size_t at = 0;
    };
    V text_;
    bool long_;
};

struct Wrote {
    V ids;
    std::optional<FinishReason> end;
    std::string error;
};
// Writes a reply; the "model" wants the tokens of `wants`, then token 1 for ever.
Wrote write(Rules rules, const V& wants) {
    static Sampler sampler(kVocabulary);
    rules.sampling.temperature = 0;
    if (rules.max_tokens == 0) rules.max_tokens = 50;
    Reply reply(std::move(rules), kVocabulary);
    Wrote w;
    std::vector<float> scores(kVocabulary);
    while (!w.end && w.ids.size() < 100) {
        std::ranges::fill(scores, 0.0f);
        scores[w.ids.size() < wants.size() ? static_cast<size_t>(wants[w.ids.size()]) : 1] = 9;
        const int32_t id = reply.choose(scores, w.ids, sampler);
        w.end = reply.push(id);
        if (id >= 0) w.ids.push_back(id);
    }
    w.error = reply.error();
    return w;
}

void replies() {
    using enum FinishReason;
    const auto is = [](const Wrote& w, const V& ids, FinishReason end) { return w.ids == ids && w.end == end; };
    check(is(write({}, {5, 6, kEndOfTurn}), {5, 6, kEndOfTurn}, stop), "the end of the turn ends a reply");
    check(is(write({}, {5, kEndOfText}), {5, kEndOfText}, stop), "so does the end of the text");
    check(is(write({.stop_ids = {8}}, {5, 8, 9}), {5, 8}, stop), "so does a stop token");
    check(is(write({.max_tokens = 3}, {5}), {5, 1, 1}, length), "so does the longest length");
    check(is(write({.one_call = true}, {kCallOpen, 7, kCallClose, 9}), {kCallOpen, 7, kCallClose}, stop), "so does the first call");
    check(is(write({.max_tokens = 4}, {kCallOpen, 7, kCallClose, 9}), {kCallOpen, 7, kCallClose, 9}, length), "if only one is wanted");

    const V words{20, 21, kThinkClose};
    const auto thinks = [&](int32_t budget, int32_t loop, int32_t most = 50) {
        return Rules{.max_tokens = most, .thinking = true, .think_budget = budget, .think_loop = loop, .wrap_up = words};
    };
    check(is(write(thinks(3, 0), {5, 6, 7, 8, 9, 10, 30, kEndOfTurn}), {5, 6, 7, 20, 21, kThinkClose, 30, kEndOfTurn}, stop),
          "a thinking that is too long ends with the words");
    check(is(write(thinks(3, 0, 6), {5, 6, 7, 8}), {5, 6, 7, kThinkClose, 1, 1}, length), "and without them where there is no room");
    check(is(write(thinks(0, 4), {5, 6, 6, 6, 6, 6, 30, kEndOfTurn}), {5, 6, 6, 6, 6, kThinkClose, 30, kEndOfTurn}, stop),
          "equal tokens end it without words");
    check(is(write(thinks(9, 4), {5, kThinkClose, 6, 6, 6, 6, 6, kEndOfTurn}), {5, kThinkClose, 6, 6, 6, 6, 6, kEndOfTurn}, stop),
          "in the answer they may repeat");

    Rules forced = thinks(0, 0);
    forced.after_thinking = {40, 41};
    check(is(write(forced, {5, kThinkClose, 9, 9, 6, kEndOfTurn}), {5, kThinkClose, 40, 41, 6, kEndOfTurn}, stop), "what must follow the thinking follows it");

    const auto text = std::make_shared<OneText>(V{50, 51}), wide = std::make_shared<OneText>(V{50, 51}, true);
    check(is(write({.grammar = text}, {5, 6}), {50, 51}, stop), "a grammar's text, and its end is the reply's");
    check(is(write({.grammar = wide}, {5, 6}), {50, 51}, stop), "the same when it answers with bits");
    Rules later{.thinking = true, .grammar = text, .grammar_start = GrammarStart::after_thinking};
    check(is(write(later, {5, 6, kThinkClose, 9}), {5, 6, kThinkClose, 50, 51}, stop), "a grammar for the answer leaves the thinking free");
    later.after_thinking = {40};
    check(is(write(later, {5, kThinkClose, 9}), {5, kThinkClose, 40, 50, 51}, stop), "it begins behind what must follow the thinking");
    const Rules call{.grammar = text, .grammar_start = GrammarStart::trigger, .grammar_trigger = kCallOpen};
    check(is(write(call, {5, kCallOpen, 9, 9, 6, kCallOpen, 8, 8, kEndOfTurn}), {5, kCallOpen, 50, 51, 6, kCallOpen, 50, 51, kEndOfTurn}, stop),
          "a grammar for calls begins with each");
    const Wrote stuck = write({.grammar = std::make_shared<OneText>(V{})}, {5});
    check(stuck.ids.empty() && stuck.end == failed && !stuck.error.empty(), "a grammar without a way on fails the reply");
    check(is(write({.stop_ids = {50}, .grammar = text}, {}), {50}, stop), "a stop token inside a grammar ends the reply");
}

// ---- places ----------------------------------------------------------------------------------------------------------

void places() {
    // Three tokens of text, a picture of 2 x 4, one token, a picture of 3 x 2, text.
    const std::vector<Picture> p{{.at = 3, .gh = 2, .gw = 4, .content = 11, .rows = {}}, {.at = 12, .gh = 3, .gw = 2, .content = 12, .rows = {}}};
    std::vector<Place> want{{0, 0, 0, 0}, {1, 1, 1, 0}, {2, 2, 2, 0}};
    for (int32_t y = 0; y < 2; ++y)
        for (int32_t x = 0; x < 4; ++x) want.push_back({3, 3 + y, 3 + x, 0});
    want.push_back({7, 7, 7, 0});   // the longer side is 4
    for (int32_t y = 0; y < 3; ++y)
        for (int32_t x = 0; x < 2; ++x) want.push_back({8, 8 + y, 8 + x, 0});
    want.push_back({11, 11, 11, 0});
    want.push_back({12, 12, 12, 0});
    bool right = true;
    for (int32_t i = 0; i < std::ssize(want); ++i) right &= place_of(p, i) == want[static_cast<size_t>(i)];
    check(right, "the places of text and pictures");
    check(!picture_at(p, 2) && picture_at(p, 3) == &p[0] && picture_at(p, 10) == &p[0] && !picture_at(p, 11) && picture_at(p, 17) == &p[1] &&
              !picture_at(p, 18), "which picture a token is of");
    V a(20, 5), b(20, 5), c(20, 5);
    auto other = p;
    other[1].content = 99;
    put_keys(a, p), put_keys(b, p), put_keys(c, other);
    const std::set<int32_t> different(a.begin() + 3, a.begin() + 11);
    check(a == b && a != c && std::equal(a.begin(), a.begin() + 12, c.begin()) && a[2] == 5 && a[11] == 5 && a[18] == 5 &&
              different.size() == 8 && *different.begin() >= 0x40000000, "a picture's keys come from its content");
}

// ---- copies from the conversation --------------------------------------------------------------------------------------

void lookup() {
    std::mt19937 random(3);
    int right = 0, all = 0;
    for (int round = 0; round < 300; ++round) {
        PromptLookup l;
        V s;
        const uint32_t letters = 2 + random() % 6;
        for (int n = 0; n < 120; ++n) {
            const auto id = static_cast<int32_t>(random() % letters);
            s.push_back(id), l.push(id);
            int length = 0, start = 0;
            for (int j = n - 1; j >= 0; --j) {   // every earlier end, the newest first
                int k = 0;
                while (k <= j && k < PromptLookup::kMaxMatch && s[static_cast<size_t>(j - k)] == s[static_cast<size_t>(n - k)]) ++k;
                if (k > length) length = k, start = j + 1;
            }
            const auto m = l.find();
            const auto next = l.proposal(m);
            ++all;
            right += m.length == length && (length == 0 || (m.start == start && std::ranges::equal(next, std::span(s).subspan(static_cast<size_t>(start)))));
        }
    }
    check(right == all, std::format("{} of {} copies are the longest and newest there are", right, all));
    PromptLookup l;
    l.push(V{1, 2, 3, 4, 9});
    l.set_side(V{1, 2, 3, 5, 6});
    l.push(V{1, 2, 3});
    const auto m = l.find();
    const auto next = l.proposal(m);
    check(m.side && !m.copy && m.length == 3 && std::ranges::equal(next, V{5, 6}), "the request's prediction comes before the prompt");
}

// ---- the choice of drafts --------------------------------------------------------------------------------------------

// Tokens per millisecond of a long reply in which the draft layer's tokens are right with the probability `layer` each, and
// in stretches of `stretch` rounds, every other one, there is a copy, right with the probability `copy`. `size`, `steps`:
// always such passes with so many of the layer's tokens instead of the rule's choice.
double simulate(double layer, double copy, int stretch, int32_t size = 0, int32_t steps = 0) {
    std::mt19937 random(11);
    std::uniform_real_distribution<double> one(0, 1);
    Drafts rule;
    PassSize pass;
    double tokens = 0, ms = 0;
    for (int round = 0, before = 0; round < 6000; ++round) {
        const int32_t match = copy > 0 && round / stretch % 2 ? 12 : 0;
        Drafts::Choice c{false, steps, 1, kDraftPassMs * std::max(0, steps - 1)};
        int32_t now = size;
        if (size == 0) {
            const auto choice = [&](int32_t k) { return rule.choose(match, match ? 7 : 0, 7, k, pass_ms(k) + kDraftPassMs); };
            std::vector<PassSize::Round> rounds;
            for (int32_t k = 2; k <= kMostPass; ++k) rounds.push_back({choice(k).tokens, pass_ms(k) + kDraftPassMs + choice(k).ms});
            now = pass.choose(rounds, 2, false);
            c = choice(now);
        }
        const double p = c.copy ? copy : layer;
        int32_t kept = 0;
        while (kept < c.count && one(random) < p) ++kept;
        if (size == 0) rule.learn(c, match, c.count, kept, kept < c.count);
        tokens += 1 + kept, ms += pass_ms(now) + kDraftPassMs + c.ms + (now != before ? kNewGraphMs : 0);
        before = now;
    }
    return tokens / ms;
}

void drafts() {
    const Drafts fresh;
    const auto choose = [](const Drafts& d, int32_t match, int32_t copies, int32_t steps, int32_t size = kMostPass) {
        return d.choose(match, copies, steps, size, pass_ms(size) + kDraftPassMs);
    };
    check(choose(fresh, 0, 0, 0).count == 0 && choose(fresh, 30, 7, 3, 1).count == 0, "without a source, or room, there is no draft");
    check(!choose(fresh, 0, 0, 3).copy && choose(fresh, 0, 0, 3).count > 0, "a new conversation drafts with the layer");
    check(choose(fresh, 30, 7, 3).copy && choose(fresh, 30, 7, 3).count == 7 && choose(fresh, 30, 7, 3, 4).count == 3, "a long match is copied");
    check(!choose(fresh, 1, 7, 3).copy, "a match of one token is not");
    for (const double p : {0.1, 0.3, 0.5, 0.7, 0.85, 0.95}) {
        double best = 0;
        for (int32_t size = 2; size <= kMostPass; ++size)
            for (int32_t n = 0; n < size; ++n) best = std::max(best, simulate(p, 0, 1, size, n));
        const double rule = simulate(p, 0, 1);
        check(rule > 0.96 * best, std::format("drafts right in {} of 100: the rule reaches {:.3f} of the best fixed size", p * 100, rule / best));
    }
    const double plain = simulate(0.6, 0, 1);
    check(simulate(0.6, 0.97, 100) > 1.2 * plain, "long good copies make it faster");
    check(simulate(0.6, 0.97, 3) > plain, "so do short ones");
    check(simulate(0.6, 0.05, 100) > 0.97 * plain && simulate(0.6, 0.05, 1) > 0.97 * plain, "bad ones cost little");

    // The size stays until another one would have saved what a new graph costs.
    PassSize size;
    using R = PassSize::Round;
    const R good{2, 20}, bad{2, 25};
    const std::vector<R> small{good, bad}, large{bad, good};
    check(size.choose(small, 2, false) == 2, "the first size is the best");
    int kept = 0;
    while (kept < 20 && size.choose(large, 2, false) == 2) ++kept;
    check(kept == static_cast<int>(kNewGraphMs / 5), std::format("the size changes after {} rounds that would have been better", kept));
    bool stays = true;
    for (int i = 0; i < 100; ++i) stays &= size.choose(i % 2 ? small : large, 2, false) == 3;
    check(stays, "it does not follow every round");
    check(size.choose(small, 2, true) == 2 && size.choose(small, 1, true) == 1, "with a new graph anyway it follows at once");
    check(size.choose({&good, 1}, 1, false) == 1, "a size that is not possible any more");
    Drafts tired;
    for (int i = 0; i < 200; ++i) tired.learn({}, 0, 1, 0, true);
    const int32_t few = choose(tired, 0, 0, 7).count;
    for (int i = 0; i < 400; ++i) {
        const auto c = choose(tired, 0, 0, 7);
        tired.learn(c, 0, c.count, c.count, false);
    }
    check(few <= 1 && choose(tired, 0, 0, 7).count >= 4, std::format("it recovers: from {} to {} drafts", few, choose(tired, 0, 0, 7).count));
}

// ---- where a request goes on --------------------------------------------------------------------------------------------

void reuse() {
    Conversation c;
    c.salt = "a", c.tokens = V{1, 2, 3, 4, 5, 6, 7, 8};
    for (const int32_t n : {2, 5}) c.snapshots.emplace_back().tokens = n;
    const auto at = [&](std::string_view salt, const V& tokens) {
        const Reuse r = reusable(c, salt, tokens, static_cast<int32_t>(tokens.size()) - 1);
        return std::pair(r.tokens, r.snapshot ? r.snapshot->tokens : 0);
    };
    using P = std::pair<int32_t, int32_t>;
    check(at("a", {1, 2, 3, 4, 5, 6, 7, 8, 9}) == P(8, 0), "a longer request goes on at the end");
    check(at("a", {1, 2, 3, 4, 5, 6, 7, 8}) == P(5, 5), "the same one goes on at a snapshot: its last token is read");
    check(at("a", {1, 2, 3, 4, 5, 6, 9, 9}) == P(5, 5), "a changed one at the last snapshot before the change");
    check(at("a", {1, 2, 3, 4, 5}) == P(2, 2) && at("a", {1, 2, 9}) == P(2, 2), "or an earlier one");
    check(at("a", {1, 9}) == P(0, 0) && at("b", {1, 2, 3, 4, 5, 6, 7, 8, 9}) == P(0, 0), "another beginning or another salt has nothing");
}

}  // namespace

int main() {
    sampler();
    replies();
    places();
    lookup();
    drafts();
    reuse();
    return result("parts_tests");
}
