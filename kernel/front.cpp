// front.cpp - the model's text side for the server (front.h).
#include "kernel/front.h"

#include <algorithm>
#include <charconv>
#include <deque>
#include <format>

#include "chat/hash.h"
#include "chat/parser.h"
#include "model/gguf.h"
#include "text/copy_views.h"
#include "text/line_numbers.h"

namespace qwen4_amd {

using namespace nibbler;

namespace {

constexpr std::string_view kModelId = "qwen4-35b-a3b";
constexpr int32_t kEnds[] = {kEndOfTurn, kEndOfText};
constexpr std::string_view kEfforts[] = {"off", "low", "high", "xhigh"};
// Written when the thinking has become too long; the model takes it for its own words and answers.
constexpr std::string_view kWrapUp = "\n\nI have thought about this long enough; time to give my answer.</think>";

// Turns the kernel's own reply events into the server's.
class QwenParser final : public Parser {
public:
    QwenParser(const text::Tokenizer& tokenizer, const QwenPrompt& prompt) : parser_(tokenizer) {
        // A call to a function nobody offered stays a call when it has a name (an agent answers "no such tool" and the
        // model corrects itself); without any tools, or when the user wants it so, it is text. A forced call comes in
        // the answer, so what looks like a call inside the thinking is thinking.
        const auto& tools = prompt.rendered.tools;
        const bool as_text = tools.empty() || prompt.strange_calls_are_text;
        parser_.reset(prompt.thinking, tools, as_text ? chat::Unknown::text : chat::Unknown::name_like,
                      !prompt.forced_call);
        // The opening stands at the end of the prompt, but the call it opens belongs to the reply. After a thinking
        // the engine writes it, and it arrives as tokens.
        if (!prompt.thinking) opening_ = prompt.opening;
    }
    bool push(int32_t id, std::vector<Event>& events) override {
        open(events);
        const bool over = parser_.push(id, own_);
        take(events);
        return over;
    }
    void finish(std::vector<Event>& events) override {
        open(events);
        parser_.finish(chat::EndReason::length, own_);
        take(events);
    }
    bool thinking() const override { return parser_.in_thinking(); }

private:
    void open(std::vector<Event>& events) {
        kept_.clear();
        for (const int32_t id : opening_) {
            parser_.push(id, own_);
            for (chat::Event& e : own_) {   // the next push takes these texts away
                e.text = kept_.emplace_back(e.text);
                e.name = kept_.emplace_back(e.name);
                e.raw = kept_.emplace_back(e.raw);
            }
            take(events);
        }
        opening_.clear();
    }
    void take(std::vector<Event>& events) {
        for (const chat::Event& e : own_) {
            Event out{.text = e.text, .name = e.name, .raw = e.raw, .call = e.call, .complete = e.complete};
            switch (e.kind) {
            case chat::EventKind::reasoning: out.kind = EventKind::reasoning; break;
            case chat::EventKind::content: out.kind = EventKind::content; break;
            case chat::EventKind::tool_start:
                out.kind = EventKind::tool_start, out.name = e.text, out.text = {};
                break;
            case chat::EventKind::tool_args: out.kind = EventKind::tool_args; break;
            case chat::EventKind::tool_end: out.kind = EventKind::tool_end; break;
            case chat::EventKind::end: continue;   // the server knows from push()
            }
            events.push_back(out);
        }
    }

    chat::Parser parser_;
    std::vector<int32_t> opening_;
    std::vector<chat::Event> own_;
    std::deque<std::string> kept_;
};

// The text of a request's `prediction`: a string, or a list of text parts.
std::string prediction_of(const json::Value& request) {
    const json::Value& content = request["prediction"]["content"];
    if (content.is_string()) return std::string(content.as_string());
    std::string s;
    for (const json::Value& part : content.items()) s += part["text"].as_string();
    return s;
}

// The place in the request's list a part names: {"image_url": {"url": "media:3"}} is 3.
Result<const Media*> source_of(const chat::Media& part, std::span<const Media* const> list) {
    const std::string_view url = part.value["image_url"]["url"].as_string();
    constexpr std::string_view kStart = "media:";
    size_t n = 0;
    const char* end = url.data() + url.size();
    const char* from = url.data() + std::min(url.size(), kStart.size());
    const auto r = std::from_chars(from, end, n);
    if (!url.starts_with(kStart) || r.ec != std::errc() || r.ptr != end || n >= list.size() || !list[n])
        return fail("'{}{}' is not one of the {} pictures that came with the request", url.substr(0, 24),
                    url.size() > 24 ? "..." : "", list.size());
    if (list[n]->kind != MediaKind::picture) return fail("{} is a video, not a picture", url);
    return list[n];
}

}  // namespace

Result<std::unique_ptr<QwenFront>> QwenFront::open(const Start& start, const Settings& settings) {
    std::unique_ptr<QwenFront> f(new QwenFront);
    // The model's first file has the tokens' texts.
    const auto file = model::Gguf::open(settings.files.parts[0], model::Gguf::Lists::read);
    if (!file) return std::unexpected(file.error());
    std::string error;
    if (!f->tokenizer_.load(file->texts("tokenizer.ggml.tokens"), &error))
        return fail("the tokens in {}: {}", model::text_of(settings.files.parts[0].filename()), error);
    f->sees_ = settings.pictures != Pictures::off;
    f->max_pixels_ = settings.max_pixels;
    f->encoder_ = std::make_unique<chat::Encoder>(f->tokenizer_);
    f->tokenizer_.encode_with_special(kWrapUp, f->wrap_up_);
    // Not the "=": the model writes it in one token with the name, and a lone one leads it to other names.
    f->tokenizer_.encode("\n<function", f->call_opening_);
    f->strange_calls_are_text_ = start.options->flag("unknown-calls-as-text");
    f->facts_ = {
        .model_id = kModelId,
        .vocab = f->tokenizer_.vocab_size(),
        .max_context = settings.files.max_context,
        .end_ids = kEnds,
        .think_open = kThinkOpen,
        .think_close = kThinkClose,
        .wrap_up = f->wrap_up_,
        .efforts = kEfforts,
        .sampling = {.temperature = 1.0f, .top_p = 0.95f, .top_k = 20},
        .calls = {.open = kCallOpen,
                  .close = kCallClose,
                  .before_name = "\n<function=",
                  .after_name = ">\n",
                  .arguments = CallFormat::Arguments::blocks,
                  .before_key = "<parameter=",
                  .after_key = ">\n",
                  .after_value = "\n</parameter>\n",
                  .end = "</function>\n",
                  .opening = f->call_opening_},
    };
    return f;
}

const chat::TokenIndex& QwenFront::index() const {
    std::call_once(index_once_, [&] { index_ = std::make_unique<chat::TokenIndex>(tokenizer_); });
    return *index_;
}

Result<std::unique_ptr<Prompt>> QwenFront::chat(std::string_view request, const RenderOptions& options) const {
    auto p = std::make_unique<QwenPrompt>();
    p->request = request;
    if (!p->document.parse(p->request))
        return fail("the request is not JSON: {}", json::message(p->document.error().code));
    std::string error;
    chat::Prompt& r = p->rendered;
    if (!encoder_->encode(p->document.root(), r, &error,
                          {.want_text = options.want_text, .add_generation_prompt = options.open_reply}))
        return fail("{}", error);
    NIBBLER_TRY(add_media(options.media, *p));
    p->tokens = std::move(r.ids);
    // A later request has the same beginning up to the tools and the system's text, up to the user's last turn, or up to
    // the reply: its thinking may be left out then.
    for (size_t i = 0; i < r.turns.size(); ++i) {
        const chat::Turn& t = r.turns[i];
        const bool begins = i > 0 && (r.turns[i - 1].role == chat::Role::system || r.turns[i - 1].message == chat::kServerTurn) &&
                            t.role != chat::Role::system;
        const bool last = t.message == chat::kGenerationPrompt || i + 2 == r.turns.size();
        if ((begins || last) && t.token_begin > 0) p->marks.push_back(static_cast<int32_t>(t.token_begin));
    }
    p->thinking = options.open_reply && r.thinking();
    p->effort = chat::effort_name(r.effort);
    p->text = r.text;
    p->forced_call = r.tool_choice == chat::ToolChoice::required || r.tool_choice == chat::ToolChoice::named;
    p->strange_calls_are_text = strange_calls_are_text_;
    if (p->forced_call && options.open_reply && !options.grammar_writes_calls) {
        tokenizer_.encode_with_special(chat::Encoder::forced_opening(r.forced_tool), p->opening);
        if (p->thinking) p->after_thinking = p->opening;
        else p->tokens.insert(p->tokens.end(), p->opening.begin(), p->opening.end());
        if (r.forced_tool.empty()) {   // among several: the opening ends before the name
            std::vector<std::string_view> names;
            for (const chat::ToolSpec& t : r.tools) names.push_back(t.name);
            auto n = std::make_shared<chat::CallNames>();
            if (n->build(index(), names)) p->names = std::move(n);
        }
    }
    p->ids = p->tokens;
    add_drafts(p->document.root(), *p);
    return p;
}

Result<> QwenFront::add_media(std::span<const Media* const> list, QwenPrompt& p) const {
    chat::Prompt& r = p.rendered;
    if (r.media.empty()) return {};
    if (!sees_) return fail("pictures are off: the model was loaded without its picture encoder (--vision)");
    std::vector<chat::MediaShape> shapes;
    for (const chat::Media& part : r.media) {
        PromptPicture& m = p.media.emplace_back();
        m.name = std::format("image {} of the request", p.media.size());
        if (part.kind != chat::MediaKind::image) return fail("this kernel reads pictures, but no videos");
        const auto source = source_of(part, list);
        if (!source) return fail_with(m.name, source.error());
        m.source = *source;
        const auto plan = media::plan_image(m.source->width, m.source->height, {.max_pixels = max_pixels_});
        if (!plan) return fail_with(m.name, plan.error());
        m.plan = *plan;
        shapes.push_back({1, m.plan.grid.h / media::kMerge, m.plan.grid.w / media::kMerge, {}});
    }
    std::vector<chat::MediaSpan> spans;
    std::string error;
    if (!chat::expand_media(r, shapes, tokenizer_, spans, &error)) return fail(Fault::broken, "{}", error);
    for (const chat::MediaSpan& s : spans) {
        const PromptPicture& m = p.media[s.media];
        const uint64_t what[] = {m.source->content, static_cast<uint64_t>(s.gh), static_cast<uint64_t>(s.gw)};
        p.pictures.push_back({static_cast<int32_t>(s.cell), s.gh, s.gw, chat::hash64(what, sizeof what), nullptr});
    }
    return {};
}

void QwenFront::add_drafts(const json::Value& request, QwenPrompt& p) const {
    if (const std::string s = prediction_of(request); !s.empty()) tokenizer_.encode(s, p.prediction);
    std::string shown;
    tokenizer_.decode(p.tokens, shown);
    const auto add = [&](const std::vector<std::string>& pieces, std::vector<int32_t>& to) {
        for (const std::string& s : pieces) {
            if (!to.empty()) to.push_back(-1);
            tokenizer_.encode(s, to);
        }
    };
    add(text::strip_line_numbers(shown), p.unnumbered);
    if (text::shows_diffs(shown)) add(text::diff_views(shown), p.views);
    const std::string_view format = request["response_format"]["type"].as_string();
    if (format == "json_object" || format == "json_schema") add(text::json_views(shown), p.views);
}

Result<std::unique_ptr<Prompt>> QwenFront::plain(std::vector<int32_t> tokens) const {
    if (tokens.empty()) return fail("the prompt is empty");
    for (const int32_t id : tokens) {
        if (id < 0 || id >= tokenizer_.vocab_size())
            return fail("{} is not a token: 0 to {} are", id, tokenizer_.vocab_size() - 1);
        if (id == kImagePad || id == kVideoPad)
            return fail("<|image_pad|> and <|video_pad|> stand for a picture's content, and this prompt has none");
    }
    auto p = std::make_unique<QwenPrompt>();
    p->tokens = std::move(tokens);
    p->ids = p->tokens;
    return p;
}

Result<std::unique_ptr<Prompt>> QwenFront::prompt(std::string_view text, bool special) const {
    std::vector<int32_t> ids;
    encode(text, special, ids);
    return plain(std::move(ids));
}
Result<std::unique_ptr<Prompt>> QwenFront::prompt(std::span<const int32_t> ids) const {
    return plain({ids.begin(), ids.end()});
}

std::unique_ptr<Parser> QwenFront::parser(const Prompt& prompt) const {
    return std::make_unique<QwenParser>(tokenizer_, static_cast<const QwenPrompt&>(prompt));
}

void QwenFront::encode(std::string_view text, bool special, std::vector<int32_t>& ids) const {
    if (special) tokenizer_.encode_with_special(text, ids);
    else tokenizer_.encode(text, ids);
}

}  // namespace qwen4_amd
