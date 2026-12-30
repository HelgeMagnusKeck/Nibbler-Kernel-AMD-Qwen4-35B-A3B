// passes.cpp - how much the model's scores depend on how many tokens a pass has, and on drafts that were taken back. One
// text is read in passes of every size, and the probabilities at each of its tokens are held against those of another way
// to read it. In exact arithmetic all are equal; what is left is rounding, and how much of it there is says whether two
// greedy texts have to be the same. GPU.
//
// usage: qwen4_amd_passes [<q4|q8|f16>] [cpu]      cpu: held against the processor's scores (minutes)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <vector>

#include "engine/loaded.h"
#include "tests/devdirs.h"

using namespace qwen4_amd;
using V = std::vector<int32_t>;

namespace {

constexpr int32_t kWritten = 160;

struct Scores {
    std::vector<std::vector<float>> at;   // logarithms of the probabilities, per token of the text
};

void normalize(const float* x, int32_t n, std::vector<float>& out) {
    out.assign(x, x + n);
    const float most = *std::ranges::max_element(out);
    double sum = 0;
    for (const float v : out) sum += std::exp(static_cast<double>(v - most));
    const float log_sum = most + static_cast<float>(std::log(sum));
    for (float& v : out) v -= log_sum;
}

struct Runner {
    std::unique_ptr<Loaded> m;
    void pass(const V& tokens, int32_t from, int32_t scores) const {
        llama_batch_ext_clear(m->batch.get());
        for (int32_t i = 0; i < std::ssize(tokens); ++i) {
            const int32_t at = llama_batch_ext_add_token(m->batch.get(), 0, tokens[static_cast<size_t>(i)]);
            const llama_pos p = from + i;
            llama_batch_ext_set_pos(m->batch.get(), at, &p);
            if (i >= std::ssize(tokens) - scores) llama_batch_ext_set_output_logits(m->batch.get(), at, true);
        }
        if (const int32_t r = llama_process(m->target.get(), LLAMA_PROCESS_TYPE_DECODE, m->batch.get())) std::printf("a pass failed: %d\n", r), std::exit(1);
    }
    void clear() const { llama_memory_seq_rm(llama_get_memory(m->target.get()), 0, -1, -1); }
    // Reads the prompt at once and what follows in passes of `size`; `wrong`: so many wrong tokens come behind each and
    // are taken back.
    Scores read(const V& text, int32_t prompt, int32_t size, int32_t wrong) const {
        clear();
        Scores s;
        pass({text.begin(), text.begin() + prompt}, 0, 1);
        normalize(llama_get_logits_ith(m->target.get(), prompt - 1), m->vocab, s.at.emplace_back());
        for (int32_t from = prompt; from < std::ssize(text);) {
            const int32_t n = std::min(size, static_cast<int32_t>(text.size()) - from);
            V tokens(text.begin() + from, text.begin() + from + n);
            for (int32_t i = 0; i < wrong; ++i) tokens.push_back(1000 + 37 * i);
            pass(tokens, from, n + wrong);
            for (int32_t i = 0; i < n; ++i) normalize(llama_get_logits_ith(m->target.get(), i), m->vocab, s.at.emplace_back());
            from += n;
            if (wrong && !llama_memory_seq_rm(llama_get_memory(m->target.get()), 0, from, -1)) std::printf("cannot take back\n"), std::exit(1);
        }
        return s;
    }
};

void compare(const char* name, const Scores& a, const Scores& b) {
    double sum = 0, most = 0, divergence = 0;
    int other = 0, equal = 0;
    for (size_t i = 0; i < a.at.size(); ++i) {
        const auto &x = a.at[i], &y = b.at[i];
        equal += x == y;
        const auto best = static_cast<size_t>(std::ranges::max_element(x) - x.begin());
        const double d = std::abs(static_cast<double>(x[best] - y[best]));
        sum += d, most = std::max(most, d), other += std::ranges::max_element(y) - y.begin() != static_cast<ptrdiff_t>(best);
        for (size_t k = 0; k < x.size(); ++k)
            if (x[k] > -15) divergence += std::exp(static_cast<double>(x[k])) * static_cast<double>(x[k] - y[k]);
    }
    const auto n = static_cast<double>(a.at.size());
    std::printf("%-44s mean %.4f  largest %.3f  divergence %.5f  another best token at %d of %zu, equal bits at %d\n", name, sum / n, most, divergence / n,
                other, a.at.size(), equal);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    Settings s;
    auto files = model::find_files(model::path_of(model::dev_model_dir()));
    if (!files) return std::fprintf(stderr, "%s\n", files.error().message.c_str()), 2;
    s.files = *files, s.context = 4096, s.draft = 0, s.copy = 16, s.pictures = Pictures::off;
    bool cpu = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "cpu")) cpu = true;
        else s.precision = argv[i][0] == 'f' ? Precision::f16 : argv[i][1] == '8' ? Precision::q8 : Precision::q4;
    }
    llama_log_set([](ggml_log_level l, const char* t, void*) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    const auto open = [&](enum ggml_backend_dev_type type) {
        auto l = Loaded::open(s, ggml_backend_dev_by_type(type));
        if (!l) std::printf("%s\n", l.error().message.c_str()), std::exit(1);
        return Runner{std::move(*l)};
    };
    text::Tokenizer tokenizer;
    std::string error;
    if (!model::dev_tokenizer(model::dev_model_dir(), tokenizer, &error)) return std::printf("%s\n", error.c_str()), 1;
    V text;
    tokenizer.encode_with_special("<|im_start|>user\nExplain in five sentences why the sky is blue and the sunset red, then write a short poem "
                                  "about a lighthouse.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", text);
    const auto prompt = static_cast<int32_t>(text.size());
    Runner gpu = open(GGML_BACKEND_DEVICE_TYPE_GPU);
    // The text: what the model writes a token at a time.
    gpu.clear();
    gpu.pass(text, 0, 1);
    for (int32_t i = 0; i < kWritten; ++i) {
        const float* x = llama_get_logits_ith(gpu.m->target.get(), i ? 0 : prompt - 1);
        text.push_back(static_cast<int32_t>(std::max_element(x, x + gpu.m->vocab) - x));
        gpu.pass({text.back()}, prompt + i, 1);
    }
    std::string shown;
    tokenizer.decode(std::span(text).subspan(static_cast<size_t>(prompt)), shown);
    std::printf("%s\n\n", shown.c_str());
    struct Way {
        int32_t size, wrong;
    };
    constexpr Way kWays[] = {{1, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {8, 0}, {9, 0}, {16, 0}, {1, 1}, {1, 3}, {2, 3}, {4, 4}};
    std::vector<Scores> all;
    for (const Way& w : kWays) all.push_back(gpu.read(text, prompt, w.size, w.wrong));
    const auto name = [](const Way& w) {
        static char s[80];
        std::snprintf(s, sizeof s, "passes of %d%s", w.size, w.wrong ? (std::string(" and ") + std::to_string(w.wrong) + " taken back").c_str() : "");
        return s;
    };
    std::printf("against passes of 1:\n");
    for (size_t i = 1; i < all.size(); ++i) compare(name(kWays[i]), all[0], all[i]);
    std::printf("against passes of 2:\n");
    for (size_t i = 3; i < all.size(); ++i) compare(name(kWays[i]), all[2], all[i]);
    if (!cpu) return 0;
    gpu.m.reset();
    const Runner slow = open(GGML_BACKEND_DEVICE_TYPE_CPU);
    const Scores right = slow.read(text, prompt, 1, 0);
    std::printf("against the processor:\n");
    compare("the processor in passes of 8", right, slow.read(text, prompt, 8, 0));
    for (size_t i = 0; i < all.size(); ++i) compare(name(kWays[i]), right, all[i]);
    return 0;
}
