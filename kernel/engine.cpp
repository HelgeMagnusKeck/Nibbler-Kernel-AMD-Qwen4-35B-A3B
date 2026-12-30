// engine.cpp - the engine for the server (engine.h): requests and status in the engine's words, and back.
#include "kernel/engine.h"

#include <algorithm>

#include "engine/engine.h"
#include "gpu/gpu.h"
#include "kernel/front.h"
#include "kernel/pictures.h"
#include "sdk/json/builder.h"

namespace qwen4_amd {

using namespace nibbler;

namespace {

constexpr int32_t kMostAlternatives = 64;

class QwenEngine final : public Engine {
public:
    QwenEngine(std::unique_ptr<Rounds> rounds, std::unique_ptr<vision::Encoder> encoder, int64_t cache, std::span<const int32_t> wrap_up)
        : rounds_(std::move(rounds)), wrap_up_(wrap_up.begin(), wrap_up.end()) {
        if (encoder) pictures_ = std::make_unique<PictureReader>(std::move(encoder), *rounds_, cache);
    }
    // The encoder's end needs the GPU to be at rest and the model still there.
    ~QwenEngine() override {
        const gpu::Closing closing;
        rounds_->run([this] { pictures_.reset(); });
        pictures_.reset();   // an engine that has stopped runs nothing any more
        rounds_.reset();
        closing.wait();
    }

    Result<> prepare(Prompt& prompt, bool cache) override {
        auto& p = static_cast<QwenPrompt&>(prompt);
        if (p.pictures.empty()) return {};
        if (!pictures_) return fail("pictures are off: the model was loaded without its picture encoder (--vision)");
        return pictures_->prepare(p, cache);
    }

    Result<uint64_t> submit(const Request& r, Sink* sink) override {
        const auto& p = static_cast<const QwenPrompt&>(*r.prompt);
        for (const Picture& picture : p.pictures)
            if (!picture.rows) return fail(Fault::broken, "the request's pictures were not read: prepare() comes before submit()");
        if (r.top_logprobs > kMostAlternatives) return fail("at most {} alternatives for a token are possible", kMostAlternatives);
        Order o;
        o.tokens = p.tokens;
        o.tokens.insert(o.tokens.end(), r.more.begin(), r.more.end());
        o.pictures = p.pictures, o.marks = p.marks;
        o.prediction = p.prediction, o.unnumbered = p.unnumbered, o.views = p.views;
        o.salt = r.cache_salt, o.cache = r.cache, o.watched = r.watched;
        Rules& rules = o.rules;
        rules.sampling = r.sampling;
        rules.stop_ids.assign(r.stop_ids.begin(), r.stop_ids.end());
        rules.max_tokens = r.max_tokens, rules.top_logprobs = r.top_logprobs, rules.one_call = r.one_call;
        rules.thinking = p.thinking && std::ranges::find(r.more, kThinkClose) == r.more.end();
        rules.think_budget = r.think_budget, rules.think_loop = r.think_loop;
        rules.wrap_up = wrap_up_;
        rules.after_thinking.assign(p.after_thinking.begin(), p.after_thinking.end());
        rules.names = p.names;
        rules.names_now = p.names && o.tokens.size() >= p.opening.size() &&
                          std::ranges::equal(p.opening, std::span(o.tokens).last(p.opening.size()));
        rules.grammar = r.grammar, rules.grammar_start = r.grammar_start, rules.grammar_trigger = r.grammar_trigger;
        return rounds_->submit(std::move(o), sink);
    }

    void cancel(uint64_t request) override { rounds_->cancel(request); }
    Status status() const override { return rounds_->status(); }

    std::string extras() const override {
        const EngineCounts c = rounds_->counts();
        std::string s;
        json::Builder b(s);
        b.begin_object();
        b.key("cache").begin_object().member("snapshots", c.snapshots).member("snapshots_taken", c.cache.snapshots_taken);
        b.member("snapshots_dropped", c.cache.snapshots_dropped).member("in_ram_mib", c.parked_bytes >> 20);
        b.member("moved_to_ram", c.cache.parked).member("moved_back", c.cache.returned).end_object();
        b.key("rounds").begin_object().member("passes", c.passes).member("draft_passes", c.draft_passes).member("written", c.written);
        b.member("draft_layer_offered", c.layer_offered).member("draft_layer_kept", c.layer_kept);
        b.member("copies_offered", c.copy_offered).member("copies_kept", c.copy_kept);
        b.member("model_ms", c.model_ms).member("choose_ms", c.choose_ms).member("draft_ms", c.draft_ms).end_object();
        if (pictures_) {
            const PictureCounts p = pictures_->counts();
            b.key("pictures").begin_object().member("asked", p.pictures).member("cache_hits", p.hits).member("encoded", p.encoded);
            b.member("tokens", p.tokens).member("decode_ms", p.decode_ms).member("encode_ms", p.encode_ms);
            b.member("cache_mib", p.bytes >> 20).end_object();
        }
        b.end_object();
        return s;
    }

private:
    std::unique_ptr<Rounds> rounds_;
    std::unique_ptr<PictureReader> pictures_;
    std::vector<int32_t> wrap_up_;
};

}  // namespace

Result<std::unique_ptr<Engine>> open_engine(const Settings& s, const Front& front, ggml_backend_dev_t device, Turns* turns) {
    auto rounds = Rounds::open(s, device, turns);
    if (!rounds) return std::unexpected(rounds.error());
    std::unique_ptr<vision::Encoder> encoder;
    if (s.pictures != Pictures::off) {
        Result<std::unique_ptr<vision::Encoder>> e = fail(Fault::busy, "the engine has stopped");
        (*rounds)->run([&] { e = vision::Encoder::open(s, (*rounds)->model(), device); });
        if (!e) return std::unexpected(e.error());
        encoder = std::move(*e);
    }
    return std::make_unique<QwenEngine>(std::move(*rounds), std::move(encoder), s.picture_cache, front.facts().wrap_up);
}

}  // namespace qwen4_amd
