// loaded.h - what the tests of the finished kernel share: the kernel file loaded as the server loads it, with the model of
// NIBBLER_MODEL_DIR, and one request with everything that came of it.
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <format>
#include <mutex>

#include "sdk/json/builder.h"
#include "sdk/json/json.h"
#include "server/models/kernel_file.h"
#include "tests/devdirs.h"
#include "tests/engine/check.h"

namespace kernel_test {

using namespace nibbler;

[[noreturn]] inline void stop(const Error& e) {
    std::printf("FAILED %s\n", e.message.c_str());
    std::exit(1);
}
template <class T>
T must(Result<T> r) {
    if (!r) stop(r.error());
    if constexpr (!std::is_void_v<T>) return std::move(*r);
}

struct TestHost final : Host {
    std::mutex mu;
    std::string warnings;
    void log(Level level, std::string_view line) override {
        std::lock_guard lock(mu);
        if (level == Level::warning || level == Level::error) warnings += line, warnings += '\n';
        if (std::getenv("KERNEL_TEST_LOG")) std::fprintf(stderr, "%.*s\n", static_cast<int>(line.size()), line.data());
    }
    std::string_view version() const override { return "test"; }
};
inline TestHost g_host;

using Set = std::vector<std::pair<std::string, std::string>>;

struct Loaded {
    std::unique_ptr<models::KernelFile> kernel;
    std::string folder = qwen4_amd::model::dev_model_dir();
    Options options;
    Start start;
    Need need;
    std::unique_ptr<Front> front;
    std::unique_ptr<Engine> engine;

    explicit Loaded(const Set& set = {}, bool open_engine = true, uint64_t pool = 0) {
        kernel = must(models::KernelFile::load(QWEN4_AMD_KERNEL, g_host));
        options = Options(kernel->options());
        for (const auto& [key, value] : set) must(options.set(key, value));
        start = {.folder = folder, .options = &options, .host = &g_host, .pool = pool};
        front = must(kernel->front(start));
        start.front = front.get();
        if (!open_engine) return;
        need = must(kernel->plan(start));
        must(kernel->start_gpu());
        engine = must(kernel->open(start));
    }
    Loaded(const Loaded&) = delete;
    Loaded& operator=(const Loaded&) = delete;

    std::string text(std::span<const int32_t> ids) const {
        std::string s;
        for (const int32_t t : ids) s += front->token_bytes(t);
        return s;
    }
    std::vector<int32_t> ids(std::string_view text) const {
        std::vector<int32_t> out;
        front->encode(text, true, out);
        return out;
    }
    // A number of the engine's extras(), as "rounds.passes".
    double extra(std::string_view group, std::string_view name) const {
        json::Document d;
        return d.parse(engine->extras()) ? d.root()[group][name].as_double() : -1;
    }
};

struct TestSink final : Sink {
    std::mutex mu;
    std::condition_variable wake;
    std::vector<int32_t> ids;
    std::vector<float> own;                          // the tokens' probabilities, and
    std::vector<std::vector<NibAlternative>> top;    // their alternatives
    std::vector<Progress> reads;
    Finish finish;
    std::string error;
    int dones = 0;

    void progress(const Progress& p) override {
        std::lock_guard lock(mu);
        reads.push_back(p);
        wake.notify_all();
    }
    void tokens(std::span<const int32_t> t, std::span<const TokenInfo> info) override {
        std::lock_guard lock(mu);
        ids.insert(ids.end(), t.begin(), t.end());
        for (const TokenInfo& i : info) own.push_back(i.logprob), top.emplace_back(i.top.begin(), i.top.end());
        wake.notify_all();
    }
    void done(const Finish& f) override {
        std::lock_guard lock(mu);
        finish = f, error = f.error, finish.error = error, ++dones;
        wake.notify_all();
    }
    template <class F>
    bool wait(F&& until) {
        std::unique_lock lock(mu);
        return wake.wait_for(lock, std::chrono::seconds(120), until);
    }
    void wait_done() {
        if (!wait([&] { return dones > 0; })) stop({"a request did not end within two minutes"});
    }
};

// A chat request of messages, the user's first; `more`: further members, each with a comma in front.
inline std::string chat(std::initializer_list<std::string_view> messages, std::string_view more = R"(,"reasoning_effort":"off")") {
    std::string s;
    json::Builder b(s);
    b.begin_object().key("messages").begin_array();
    bool user = true;
    for (const std::string_view m : messages) {
        b.begin_object().member("role", user ? "user" : "assistant").member("content", m).end_object();
        user = !user;
    }
    b.end_array();
    return s + std::string(more) + "}";
}

struct Asked {
    std::unique_ptr<Prompt> prompt;
    TestSink sink;
    uint64_t id = 0;
};
using Change = std::function<void(Request&)>;
// Submits a request at temperature 0; `change` may alter it.
inline std::unique_ptr<Asked> begin(Loaded& m, std::string_view json, int32_t most, const Change& change = {},
                                    std::span<const Media* const> media = {}) {
    auto a = std::make_unique<Asked>();
    a->prompt = must(m.front->chat(json, {.media = media}));
    if (!media.empty()) must(m.engine->prepare(*a->prompt, true));
    Request r;
    r.prompt = a->prompt.get(), r.max_tokens = most, r.sampling.temperature = 0;
    if (change) change(r);
    a->id = must(m.engine->submit(r, &a->sink));
    return a;
}
inline std::unique_ptr<Asked> ask(Loaded& m, std::string_view json, int32_t most, const Change& change = {},
                                  std::span<const Media* const> media = {}) {
    auto a = begin(m, json, most, change, media);
    a->sink.wait_done();
    return a;
}

}  // namespace kernel_test
