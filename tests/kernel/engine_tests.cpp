// engine_tests.cpp - the finished kernel on the GPU, through its file: the same text with and without drafts, from the cache
// and read anew, alone and beside others; going on at the end, at a snapshot and out of the system's memory; cancelling;
// grammars, thinking limits and probabilities; pictures; and opening it again without anything left behind.
//
//   qwen4_amd_engine_tests [part]...     drafts cache together rules pictures cpu reopen memory; all of them without a name
#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <thread>

#include "tests/kernel/loaded.h"

using namespace kernel_test;

namespace {

using V = std::vector<int32_t>;

constexpr std::string_view kQuestions[] = {
    "Write a Python function that parses an ISO 8601 date without libraries. Code only.",
    "Explain in five sentences why the sky is blue and the sunset red.",
    "Write a short poem about a lighthouse.",
    "List the first 40 prime numbers, comma separated.",
    "Repeat this three times, word for word: The quick brown fox jumps over the lazy dog, and then it sleeps for three hours.",
    "Schreibe eine kurze Geschichte über einen Fuchs, der das Fliegen lernt.",
};

// Text of about `lines` * 16 tokens in which no line is another's copy.
std::string long_text(int lines, int from = 0) {
    std::string s;
    for (int i = from; i < from + lines; ++i)
        s += std::format("Entry {}: sensor {} measured {}.{} degrees at station {}.\n", i, i * 7919 % 1000, i * 31 % 40, i * 17 % 10, i * 104729 % 97);
    return s;
}

int32_t common(const V& a, const V& b) { return static_cast<int32_t>(std::ranges::mismatch(a, b).in1 - a.begin()); }

// Two greedy texts that must be equal but for rounding: a prompt read in other parts goes through the same formulas with
// other sums, so where two tokens were nearly as likely, the other one may come.
bool same_text(Loaded& m, std::string_view request, const V& a, const V& b, std::string_view what,
               std::span<const Media* const> media = {}) {
    if (a == b) return check(true, what);
    const int32_t at = common(a, b);
    if (at == std::ssize(a) || at == std::ssize(b)) return check(false, std::format("{}: one text is longer, from token {}", what, at));
    const auto again = ask(m, request, 1, [&](Request& r) { r.more = std::span(a).first(static_cast<size_t>(at)), r.top_logprobs = 4, r.cache = false; }, media);
    float gap = 99;
    if (!again->sink.top.empty()) {
        float pa = -99, pb = -99;
        for (const NibAlternative& t : again->sink.top[0]) {
            if (t.id == a[static_cast<size_t>(at)]) pa = t.logprob;
            if (t.id == b[static_cast<size_t>(at)]) pb = t.logprob;
        }
        gap = std::abs(pa - pb);
    }
    std::printf("  %s: another token at %d, where the two were %.3f apart\n", std::string(what).c_str(), at, static_cast<double>(gap));
    return check(gap < 1.0f, std::format("{}: the texts differ at token {}, by {:.3f}", what, at, gap));
}

// Drafts change the speed and nothing else: with whatever settings, the tokens are the same. Only without any draft
// single tokens go through the model, by another of Vulkan's programs, and its rounding may decide between two that are
// nearly as likely.
void drafts() {
    const Set settings[] = {{{"draft", "3"}, {"copy", "7"}}, {{"draft", "7"}, {"copy", "0"}}, {{"draft", "0"}, {"copy", "7"}}, {{"draft", "0"}, {"copy", "0"}}};
    std::vector<V> first;
    for (const Set& s : settings) {
        Set all = s;
        all.insert(all.end(), {{"context", "8192"}, {"vision", "off"}});
        Loaded m(all);
        double ms = 0;
        int32_t n = 0, drafted = 0, kept = 0;
        const std::string name = std::format("draft {} copy {}", s[0].second, s[1].second);
        const bool none = s[0].second == "0" && s[1].second == "0";
        for (size_t i = 0; i < std::size(kQuestions); ++i) {
            const auto a = ask(m, chat({kQuestions[i]}), 250);
            check(a->sink.finish.reason != FinishReason::failed && !a->sink.reads.empty(), "a reply");
            if (&s == settings) first.push_back(a->sink.ids);
            else if (none) same_text(m, chat({kQuestions[i]}), first[i], a->sink.ids, std::format("{}, question {}", name, i + 1));
            else check(a->sink.ids == first[i], std::format("{}, question {}: another text from token {}", name, i + 1, common(a->sink.ids, first[i])));
            n += a->sink.finish.written, ms += a->sink.finish.write_ms, drafted += a->sink.finish.drafted, kept += a->sink.finish.drafts_kept;
        }
        check(none ? drafted == 0 : kept > 0 && kept <= drafted, "drafts are kept");
        std::printf("  %s: %.1f tokens/s, %d of %d drafts kept, model %.1f s, choosing %.1f s, draft layer %.1f s\n", name.c_str(), n * 1000 / ms, kept,
                    drafted, m.extra("rounds", "model_ms") / 1000, m.extra("rounds", "choose_ms") / 1000, m.extra("rounds", "draft_ms") / 1000);
    }
}

void cache() {
    Loaded m({{"context", "24576"}, {"vision", "off"}});
    const std::string text = long_text(130) + "Which station had entry 117? Answer with one sentence.";
    const auto fresh = [&](std::string_view request, int32_t most) { return ask(m, request, most, [](Request& r) { r.cache = false; })->sink.ids; };

    const auto first = ask(m, chat({text}), 60);
    const std::string answer = m.text(first->sink.ids).substr(0, m.text(first->sink.ids).find("<|im_end|>"));
    check(first->sink.finish.cached_tokens == 0 && first->sink.finish.reason == FinishReason::stop && answer.find(std::to_string(117 * 104729 % 97)) != std::string::npos,
          "a long prompt is read right: " + answer);
    // The conversation goes on where it was.
    const std::string next = chat({text, answer, "And entry 118?"});
    const auto second = ask(m, next, 60);
    const int32_t prompt = second->sink.finish.prompt_tokens;
    check(second->sink.finish.cached_tokens >= prompt - 80, std::format("the next question goes on: {} of {} tokens were there", second->sink.finish.cached_tokens, prompt));
    // The same question again: all but the last tokens are there, at a snapshot.
    const auto again = ask(m, next, 60);
    check(again->sink.finish.cached_tokens > prompt - 400, std::format("asked again: {} of {}", again->sink.finish.cached_tokens, prompt));
    // Another end.
    const std::string other = chat({text, answer, "Name the sensor of entry 12, please."});
    const auto third = ask(m, other, 60);
    check(third->sink.finish.cached_tokens > prompt - 400, std::format("another question in its place: {} of {}", third->sink.finish.cached_tokens, third->sink.finish.prompt_tokens));
    // Another conversation takes the slot, and this one comes back from the system's memory.
    const auto between = ask(m, chat({long_text(100, 5000) + "What is entry 5003 about?"}), 30);
    check(between->sink.finish.cached_tokens < 40 && m.extra("cache", "moved_to_ram") >= 1, "another conversation makes the first one move");
    const auto back = ask(m, next, 60);
    check(back->sink.finish.cached_tokens > prompt - 400 && m.extra("cache", "moved_back") >= 1,
          std::format("it comes back: {} of {}", back->sink.finish.cached_tokens, prompt));
    // A snapshot is exact: the last part of a prompt, read again from it, gives the same probabilities to the bit; so does
    // one that has been in the system's memory meanwhile.
    const auto told = [](Request& r) { r.top_logprobs = 3; };
    const auto one = ask(m, other, 40, [&](Request& r) { told(r), r.cache_salt = "exact"; });
    const auto two = ask(m, other, 40, [&](Request& r) { told(r), r.cache_salt = "exact"; });
    ask(m, chat({long_text(60, 7000) + "What is entry 7003 about?"}), 10);
    const double came_back = m.extra("cache", "moved_back");
    const auto three = ask(m, other, 40, [&](Request& r) { told(r), r.cache_salt = "exact"; });
    check(one->sink.finish.cached_tokens == 0 && two->sink.finish.cached_tokens > 0 && one->sink.ids == two->sink.ids && one->sink.own == two->sink.own,
          "a snapshot is exact");
    check(m.extra("cache", "moved_back") == came_back + 1 && one->sink.ids == three->sink.ids && one->sink.own == three->sink.own,
          "so is a conversation that was in the system's memory");
    // Parts of other sizes round differently, but the reply is that of a prompt read as a whole.
    const V want = fresh(next, 60);
    same_text(m, next, want, second->sink.ids, "going on at the end");
    same_text(m, next, want, again->sink.ids, "going on at a snapshot");
    same_text(m, next, want, back->sink.ids, "going on out of the system's memory");
    same_text(m, other, fresh(other, 60), third->sink.ids, "another question");
    const auto salted = ask(m, next, 4, [](Request& r) { r.cache_salt = "someone else"; });
    check(salted->sink.finish.cached_tokens == 0, "another salt has another cache");
    // Cancelled in the middle of a prompt: what was read is there for the next one.
    const std::string longer = chat({long_text(700, 20000) + "Done?"});
    const auto cut = begin(m, longer, 10);
    cut->sink.wait([&] { return !cut->sink.reads.empty() && cut->sink.reads.back().processed > 2000; });
    const auto t0 = std::chrono::steady_clock::now();
    m.engine->cancel(cut->id);
    cut->sink.wait_done();
    const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(cut->sink.finish.reason == FinishReason::cancelled && cut->sink.ids.empty() && took < 1500,
          std::format("a prompt is cancelled after {:.0f} ms", took));
    const auto rest = begin(m, longer, 10);
    rest->sink.wait([&] { return !rest->sink.reads.empty(); });
    m.engine->cancel(rest->id);
    rest->sink.wait_done();
    check(rest->sink.finish.cached_tokens >= 2000, std::format("and read on from token {}", rest->sink.finish.cached_tokens));
}

void together() {
    Loaded m({{"context", "8192"}, {"slots", "3"}, {"vision", "off"}});
    std::vector<V> alone;
    for (const auto q : kQuestions) alone.push_back(ask(m, chat({q}), 200, [](Request& r) { r.cache = false; })->sink.ids);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<Asked>> all;
    for (const auto q : kQuestions) all.push_back(begin(m, chat({q}), 200));
    const auto late = begin(m, chat({"A request nobody waits for."}), 200);
    m.engine->cancel(late->id);
    const auto cut = begin(m, chat({"Count to one thousand."}), 1000);
    cut->sink.wait([&] { return cut->sink.ids.size() > 20; });
    m.engine->cancel(cut->id);
    cut->sink.wait_done(), late->sink.wait_done();
    check(cut->sink.finish.reason == FinishReason::cancelled && cut->sink.ids.size() < 100, "a reply is cancelled");
    check(late->sink.finish.reason == FinishReason::cancelled && late->sink.ids.empty(), "so is a request that waits");
    size_t tokens = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        all[i]->sink.wait_done();
        tokens += all[i]->sink.ids.size();
        same_text(m, chat({kQuestions[i]}), alone[i], all[i]->sink.ids, std::format("beside others, question {}", i + 1));
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const Status st = m.engine->status();
    check(st.slots.size() == 3 && st.queued == 0 && std::ranges::all_of(st.slots, [](const Slot& x) { return x.state == SlotState::idle; }),
          "afterwards every slot is free");
    std::printf("  three at once: %.1f tokens/s together\n", static_cast<double>(tokens) / s);
}

// Allows the digits and, after `most` of them, only the end of the turn.
struct Digits final : Grammar {
    std::set<int32_t> digits;
    int32_t end, most;
    Digits(const Front& f, int32_t n) : end(f.facts().end_ids[0]), most(n) {
        for (int32_t id = 0; id < f.facts().vocab; ++id)
            if (const auto t = f.token_bytes(id); t.size() == 1 && t[0] >= '0' && t[0] <= '9') digits.insert(id);
    }
    struct State final : GrammarState {
        const Digits& g;
        int32_t n = 0;
        explicit State(const Digits& of) : g(of) {}
        bool accept(int32_t id) override { return n < g.most && g.digits.contains(id) ? ++n, true : false; }
        void rollback(int32_t k) override { n -= k; }
        int32_t fill(std::span<uint32_t>, std::vector<int32_t>& list, int32_t) override {
            if (n >= g.most) return list.assign({g.end}), 1;
            list.assign(g.digits.begin(), g.digits.end());
            return static_cast<int32_t>(list.size());
        }
        bool done() const override { return n >= g.most; }
    };
    std::unique_ptr<GrammarState> start() const override { return std::make_unique<State>(*this); }
};

void rules() {
    Loaded m({{"context", "8192"}, {"vision", "off"}});
    const Facts& f = m.front->facts();
    const auto digits = std::make_shared<Digits>(*m.front, 12);
    const auto a = ask(m, chat({"Tell me a story."}), 100, [&](Request& r) { r.grammar = digits; });
    check(a->sink.ids.size() == 12 && a->sink.finish.reason == FinishReason::stop && std::ranges::all_of(m.text(a->sink.ids), [](char c) { return c >= '0' && c <= '9'; }),
          "a grammar holds the reply: " + m.text(a->sink.ids));
    const std::string hard = chat({"Prove that there are infinitely many primes of the form 4k+3, then check the proof twice."}, R"(,"reasoning_effort":"high")");
    const auto b = ask(m, hard, 400, [](Request& r) { r.think_budget = 60; });
    const auto close = std::ranges::find(b->sink.ids, f.think_close);
    check(b->prompt->thinking && close - b->sink.ids.begin() == 60 + std::ssize(f.wrap_up) - 1 && std::equal(f.wrap_up.begin(), f.wrap_up.end(), close + 1 - std::ssize(f.wrap_up)),
          "a thinking that is too long ends with the words for it");
    check(b->sink.ids.end() - close > 20, "and an answer follows");
    // Probabilities: every token's own is that of its place among the alternatives, and they add up to less than 1.
    const auto c = ask(m, chat({"Name three rivers."}), 40, [](Request& r) { r.top_logprobs = 5; });
    bool right = c->sink.own.size() == c->sink.ids.size() && c->sink.top.size() == c->sink.ids.size();
    for (size_t i = 0; right && i < c->sink.ids.size(); ++i) {
        const auto& top = c->sink.top[i];
        double sum = 0;
        for (const NibAlternative& t : top) sum += std::exp(static_cast<double>(t.logprob));
        right &= top.size() == 5 && top[0].id == c->sink.ids[i] && std::abs(top[0].logprob - c->sink.own[i]) < 1e-5f && sum <= 1.0001;
    }
    check(right, "the probabilities at temperature 0");
    const auto drawn = [&](uint64_t seed) {
        return ask(m, chat({"Invent a name for a boat and say why."}), 80, [&](Request& r) {
                   r.sampling.temperature = 1, r.sampling.seed = seed;
               })->sink.ids;
    };
    const V one = drawn(1), same = drawn(1), two = drawn(2);
    std::printf("  a seed repeats %d of %zu tokens; another seed %d\n", common(one, same), one.size(), common(one, two));
    check(one != two, "another seed writes another text");
    const auto stop_id = m.ids("4")[0];
    const auto d = ask(m, chat({"Count from 1 to 9, only the digits."}), 80, [&](Request& r) { r.stop_ids = {&stop_id, 1}; });
    check(!d->sink.ids.empty() && d->sink.ids.back() == stop_id && d->sink.finish.reason == FinishReason::stop, "a stop token stops");
    const auto e = ask(m, chat({"Count from 1 to 90."}), 17);
    check(e->sink.ids.size() == 17 && e->sink.finish.reason == FinishReason::length, "the longest length is kept to the token");
    // The context full to its last token but the eight the server leaves free.
    std::string text = long_text(330);
    auto p = must(m.front->chat(chat({text}), {}));
    const int32_t room = m.need.context - static_cast<int32_t>(p->ids.size()) - 8;
    check(room > 0, "the prompt fits");
    const auto g = ask(m, chat({text + "Repeat all entries."}), m.need.context - static_cast<int32_t>(must(m.front->chat(chat({text + "Repeat all entries."}), {}))->ids.size()) - 8);
    check(g->sink.finish.reason == FinishReason::length || g->sink.finish.reason == FinishReason::stop, "a context can be filled");
    std::printf("  filled a context of %d tokens with %d + %d\n", m.need.context, g->sink.finish.prompt_tokens, g->sink.finish.written);
}

// A picture of vertical stripes.
struct Stripes final : Media {
    std::vector<uint32_t> colours;
    Stripes(int32_t w, int32_t h, std::vector<uint32_t> c) : colours(std::move(c)) {
        static uint64_t next = 1000;
        kind = MediaKind::picture, width = w, height = h, frames = 1, content = ++next;
    }
    Result<> read(std::span<const int64_t>, const std::function<void(std::span<const uint8_t>)>& frame) const override {
        std::vector<uint8_t> rgb(static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
        for (size_t i = 0; i < rgb.size(); ++i) {
            const size_t x = i / 3 % static_cast<size_t>(width);
            rgb[i] = static_cast<uint8_t>(colours[x * colours.size() / static_cast<size_t>(width)] >> (16 - 8 * (i % 3)));
        }
        frame(rgb);
        return {};
    }
};

std::string look(std::string_view question, int pictures) {
    std::string s = R"({"reasoning_effort":"off","messages":[{"role":"user","content":[)";
    for (int i = 0; i < pictures; ++i) s += std::format(R"({{"type":"image_url","image_url":{{"url":"media:{}"}}}},)", i);
    return s + std::format(R"({{"type":"text","text":"{}"}}]}}]}})", question);
}

void pictures() {
    Loaded m({{"context", "16384"}});
    if (!m.need.abilities.pictures) return std::printf("  this model has no picture encoder\n"), void();
    const Stripes red(640, 480, {0xE01010}), flag(900, 600, {0x0000C0, 0xFFFFFF, 0xD00000}), wide(1600, 500, {0x10A010, 0xF0E010});
    const Media* one[] = {&red};
    const auto a = ask(m, look("Which colour fills this picture? One word.", 1), 20, {}, one);
    check(m.text(a->sink.ids).find("ed") != std::string::npos, "a red picture: " + m.text(a->sink.ids));
    const Media* three[] = {&flag, &red, &wide};
    const std::string question = look("Describe each picture in a few words: the colours of its vertical stripes, from left to right.", 3);
    const auto b = ask(m, question, 120, {}, three);
    const std::string text = m.text(b->sink.ids);
    const auto has = [&](std::string_view w) { return std::ranges::search(text, w, {}, [](char c) { return std::tolower(c); }).begin() != text.end(); };
    std::printf("  %s\n", text.c_str());
    check(has("blue") && has("white") && has("red") && has("green") && has("yellow"), "three pictures: " + text);
    const double encoded = m.extra("pictures", "encoded");
    const auto c = ask(m, question, 120, {}, three);
    check(m.extra("pictures", "encoded") == encoded && c->sink.finish.cached_tokens > 0, std::format("asked again: no picture is encoded, {} of {} tokens are there",
          c->sink.finish.cached_tokens, c->sink.finish.prompt_tokens));
    check(b->sink.ids == c->sink.ids, "and the reply is the same");
    std::printf("  pictures: %.0f encoded in %.0f ms\n", encoded, m.extra("pictures", "encode_ms"));
}

void reopen() {
    V first;
    uint64_t free = 0;
    for (int round = 0; round < 3; ++round) {
        {
            Loaded m({{"context", "16384"}});
            const auto a = ask(m, chat({kQuestions[1]}), 100);
            if (round == 0) first = a->sink.ids;
            check(!first.empty() && a->sink.ids == first, std::format("start {}: the same tokens", round + 1));
        }
        const auto kernel = must(models::KernelFile::load(QWEN4_AMD_KERNEL, g_host));
        const auto memory = kernel->memory();
        if (!check(memory.has_value(), "the card's memory is known")) return;
        std::printf("  after start %d: %.0f MiB free\n", round + 1, static_cast<double>(memory->gpu) / (1 << 20));
        if (round > 0) check(memory->gpu + (48u << 20) > free, "nothing is left behind");
        free = memory->gpu;
    }
}

// The same on the processor.
void pictures_on_the_processor() {
    Loaded m({{"context", "8192"}, {"vision", "cpu"}});
    if (!m.need.abilities.pictures) return std::printf("  this model has no picture encoder\n"), void();
    const Stripes flag(320, 240, {0x0000C0, 0xF0E010});
    const Media* one[] = {&flag};
    const auto a = ask(m, look("Which two colours have the stripes of this picture?", 1), 40, {}, one);
    const std::string text = m.text(a->sink.ids);
    check(text.find("lue") != text.npos && text.find("ellow") != text.npos, "a picture read by the processor: " + text);
}

// What the process holds after prompts that nearly fill the context, writing, a conversation that made room for another and
// the largest picture is no more than the plan said, on the card and of the system's memory.
void memory() {
    struct Case {
        Set settings;
        int lines;           // of the first prompt, about 25 tokens each
        double unused = 0;   // MiB planned for a longer prompt than this one
    };
    const Case cases[] = {{{{"context", "32768"}}, 1150},
                          {{{"context", "131072"}}, 70, 190},
                          {{{"context", "16384"}, {"slots", "3"}, {"vision", "off"}}, 550},
                          {{{"context", "32768"}, {"step", "1024"}, {"vision", "off"}}, 1150},
                          {{{"context", "32768"}, {"kv", "q8"}, {"vision", "off"}}, 1150},
                          {{{"context", "8192"}, {"kv", "f16"}, {"cpu-layers", "10"}}, 250}};
    for (const Case& c : cases) {
        Loaded m(c.settings);
        std::string name;
        for (const auto& [key, value] : c.settings) name += key + " " + value + " ";
        const auto held = [&] { return must(m.kernel->held() ? Result<nibbler::HeldMemory>(m.kernel->held()->memory) : fail("held")); };
        const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1 << 20); };
        const double planned = mib(m.need.device_fixed + m.need.pool_want), loaded = mib(held().gpu);
        const auto first = ask(m, chat({long_text(c.lines)}), 20);
        const double read = mib(held().gpu);
        ask(m, chat({long_text(60, 90000)}), 60);
        if (m.need.abilities.pictures) {
            const Stripes large(1448, 1448, {0xE01010, 0x0000C0});
            const Media* one[] = {&large};
            ask(m, look("What is this?", 1), 20, {}, one);
        }
        const double all = mib(held().gpu), mapped = mib(held().mapped), pinned = mib(m.need.pinned);
        std::printf("  %splanned %.0f MiB, loaded %.0f, after %zu tokens %.0f, at the end %.0f; of the system's planned %.0f, taken %.0f\n", name.c_str(),
                    planned, loaded, first->prompt->ids.size(), read, all, pinned, mapped);
        check(all <= planned && all > planned - 200 - c.unused, std::format("{}: {:.0f} MiB more than planned", name, all - planned));
        check(mapped <= pinned, std::format("{}: {:.0f} MiB more of the system's memory than planned", name, mapped - pinned));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::pair<std::string_view, void (*)()> parts[] = {{"drafts", drafts}, {"cache", cache}, {"together", together},
                                                             {"rules", rules}, {"pictures", pictures}, {"cpu", pictures_on_the_processor}, {"reopen", reopen},
                                                             {"memory", memory}};
    for (const auto& [name, run] : parts) {
        if (argc > 1 && std::none_of(argv + 1, argv + argc, [&](const char* a) { return a == name; })) continue;
        std::printf("%s\n", std::string(name).c_str());
        const auto t0 = std::chrono::steady_clock::now();
        run();
        std::printf("  %.0f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::fflush(stdout);
    }
    check(g_host.warnings.empty(), "llama.cpp has complained: " + g_host.warnings.substr(0, 1000));
    return result("engine_tests");
}
