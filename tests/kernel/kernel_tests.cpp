// kernel_tests.cpp - the part of the kernel that faces the server, without a GPU: which cards and folders it accepts and what
// it says about the others, the options, what a start needs, prompts with a forced tool call, replies as the server's
// events. Needs the model's files; reads their headers and the tokenizer.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <thread>

#include "engine/memory.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "tests/devdirs.h"
#include "tests/engine/check.h"

using namespace nibbler;
using namespace qwen4_amd;
namespace fs = std::filesystem;

extern "C" const NibKernel* nibbler_kernel(void);
namespace qwen4_amd {
Result<> runs_on(const Device& d);
}

namespace {

bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

NibStr str(std::string_view s) { return {s.data(), s.size()}; }
NibError into(std::string& s) {
    return {&s, [](void* to, int32_t, NibStr why) { static_cast<std::string*>(to)->assign(why.data, why.size); }};
}

void gpus() {
    for (const char* arch : {"gfx1030", "gfx1031", "gfx1100", "gfx1151", "gfx1201"})
        check(runs_on({.arch = arch, .name = "the card"}).has_value(), std::format("runs on {}", arch));
    for (const char* arch : {"gfx1010", "gfx90a", "gfx803", ""}) {
        const auto r = runs_on({.arch = arch, .name = "the card"});
        check(!r && has(r.error().message, "gfx1030") && has(r.error().message, "the card"), std::format("refuses '{}'", arch));
    }
}

void folders(const std::string& model) {
    const auto probe = [](std::string_view folder, NibModel& m, std::string& why) {
        why.clear();
        m = {.size = sizeof m};
        return nibbler_kernel()->probe(str(folder), &m, into(why)) != 0;
    };
    NibModel m;
    std::string why;
    check(probe(model, m, why) && m.max_context == 1048576 && std::string_view(m.id.data, m.id.size) == "qwen4-35b-a3b", "knows its model: " + why);
    const auto folder = fs::temp_directory_path() / "qwen4_amd-kernel-tests";
    fs::remove_all(folder);
    fs::create_directories(folder);
    check(!probe(folder.string(), m, why) && has(why, "no GGUF"), "refuses an empty folder: " + why);
    check(!probe((folder / "nowhere").string(), m, why), "refuses a folder that is not there");
    std::ofstream(folder / "a.gguf") << "GGUF and then nothing that makes sense";
    check(!probe(folder.string(), m, why) && !why.empty(), "refuses a damaged file: " + why);
    fs::remove(folder / "a.gguf");

    // A folder with two models, and an encoder above it.
    const auto files = model::find_files(model::path_of(model));
    if (!files) return;
    const auto below = folder / "models" / "one";
    fs::create_directories(below);
    for (const fs::path& part : files->parts) fs::create_symlink(fs::absolute(part), below / part.filename());
    const auto alone = model::find_files(below);
    check(alone && alone->parts.size() == files->parts.size() && alone->pictures.empty(), "links are files too");
    if (!files->pictures.empty()) {
        fs::create_symlink(fs::absolute(files->pictures), folder / "models" / "mmproj.gguf");
        for (const fs::path& name : {below, below / ""}) {
            const auto above = model::find_files(name);
            check(above && above->pictures.filename() == "mmproj.gguf", "finds the picture encoder in the folder above");
        }
    }
    if (files->parts.size() == 1) {
        fs::create_symlink(fs::absolute(files->parts[0]), below / "second.gguf");
        const auto two = model::find_files(below);
        check(!two && has(two.error().message, "--file"), "two models: one must be named");
        check(probe(below.string(), m, why), "but it is a folder of this kernel: " + why);
        const auto named = model::find_files(below, "second.gguf");
        check(named && named->parts[0].filename() == "second.gguf", "a named file is taken");
        const auto none = model::find_files(below, "third.gguf");
        check(!none && has(none.error().message, "third.gguf"), "a named file that is not there");
    }
    fs::remove_all(folder);
}

void option_table(const std::string& model) {
    const auto make = [&](std::initializer_list<std::pair<const char*, const char*>> set) {
        Options o(options());
        for (const auto& [name, value] : set)
            if (const auto r = o.set(name, value); !r) check(false, r.error().message);
        return settings({.folder = model, .options = &o});
    };
    const auto d = make({});
    if (!check(d.has_value(), "the defaults make a start")) return std::printf("%s\n", d.error().message.c_str()), void();
    check(d->context == 0 && d->slots == 1 && d->precision == Precision::q4 && d->cpu_layers == 0 && d->draft == 5 && d->copy == 7 &&
              d->step == 512 && d->snapshots == 16 && d->ram_cache == 2ll << 30 && d->threads == 0, "the defaults");
    check(d->pictures == (d->files.pictures.empty() ? Pictures::off : Pictures::gpu), "pictures are on where their file is");
    const auto e = make({{"context", "50000"}, {"slots", "3"}, {"kv", "q8"}, {"cpu-layers", "7"}, {"draft", "0"}, {"copy", "5"}, {"step", "2048"},
                         {"snapshots", "0"}, {"ram-cache-mib", "0"}, {"vision", "off"}, {"threads", "5"}});
    check(e && e->context == 49920 && e->slots == 3 && e->precision == Precision::q8 && e->cpu_layers == 7 && e->draft == 0 && e->copy == 5 &&
              e->step == 2048 && e->chunk >= 2048 && e->snapshots == 0 && e->ram_cache == 0 && e->pictures == Pictures::off && e->threads == 5,
          "what is set arrives");
    const auto refused = [&](std::initializer_list<std::pair<const char*, const char*>> set, std::string_view says) {
        const auto r = make(set);
        check(!r && has(r.error().message, says), says);
    };
    refused({{"slots", "9"}}, "slots is 9");
    refused({{"context", "2000000"}}, "context is 2000000");
    refused({{"context", "100"}}, "context is 100");
    refused({{"draft", "8"}}, "draft is 8");
    refused({{"copy", "8"}}, "copy is 8");
    refused({{"cpu-layers", "41"}}, "cpu-layers is 41");
    refused({{"file", "no-such.gguf"}}, "no-such.gguf");
    refused({{"pictures-file", "no such file"}}, "no such file");
}

// What a start plans for: more context needs more, and the context chosen for a card fits it.
void needs(const std::string& model) {
    Options o(options());
    auto s = settings({.folder = model, .options = &o});
    if (!s) return;
    const auto m = qwen4_amd::Memory::of(*s);
    if (!check(m.has_value(), "the memory of a start")) return;
    bool grows = true, fits = true, full = true;
    for (int32_t c = 8192; c <= 262144; c += 8192) grows &= m->need(c).card(1) > m->need(c - 4096).card(1);
    check(grows, "a longer context needs more");
    for (const uint64_t gib : {12, 13, 14, 15, 16, 20, 24}) {
        const uint64_t bytes = gib << 30;
        const int32_t c = m->largest(bytes);
        fits &= c == 0 || m->need(c).card(1) <= bytes;
        full &= c == std::min(s->files.max_context, kUsualContext) || m->need(std::max(c, kLeastContext) + 2048).card(1) > bytes;
    }
    check(fits && full, "the largest context for a card fits it, and a larger one would not");
    check(m->largest(4ull << 30) == 0, "a card that is too small has none");
    s->cpu_layers = 20;
    const auto part = qwen4_amd::Memory::of(*s);
    check(part && part->need(8192).card(1) + (3ull << 30) < m->need(8192).card(1) && part->need(8192).mapped > m->need(8192).mapped,
          "experts on the processor make room on the card");
}

struct Text {
    std::string reasoning, content, calls;   // a call as name(arguments), "..." behind an unfinished one
    int events = 0;
};
Text read(const QwenFront& f, const Prompt& p, std::string_view reply, bool end) {
    Text t;
    std::string streamed;
    const auto parser = f.parser(p);
    std::vector<Event> events;
    std::vector<int32_t> ids;
    f.encode(reply, true, ids);
    if (end) ids.push_back(kEndOfTurn);
    const auto take = [&] {
        for (const Event& e : events) {
            ++t.events;
            switch (e.kind) {
            case EventKind::reasoning: t.reasoning += e.text; break;
            case EventKind::content: t.content += e.text; break;
            case EventKind::tool_start: t.calls += e.name, streamed.clear(); break;
            case EventKind::tool_args: streamed += e.text; break;
            case EventKind::tool_end:
                t.calls += "(" + streamed + ")" + (e.complete ? "" : "...");
                check(!e.name.empty() && !e.text.empty(), "a call's end repeats its name and arguments");
                break;
            }
        }
        events.clear();
    };
    bool over = false;
    for (const int32_t id : ids) {
        over = parser->push(id, events);
        take();
    }
    check(over == end, "the end token ends the reply, and nothing else");
    if (!over) parser->finish(events), take();
    return t;
}

constexpr std::string_view kTools =
    R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},)"
    R"({"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{}}}}])";

void prompts(const QwenFront& f) {
    const auto chat = [&](std::string_view more) {
        std::string r = R"({"messages":[{"role":"user","content":"Hello"}])";
        if (!more.empty()) r += "," + std::string(more);
        return f.chat(r + "}", {});
    };
    const auto of = [](const Result<std::unique_ptr<Prompt>>& p) -> const QwenPrompt& {
        return static_cast<const QwenPrompt&>(**p);
    };
    const auto plain = chat({});
    check(plain && (*plain)->thinking && (*plain)->effort == "high" && (*plain)->after_thinking.empty() &&
              !of(plain).rendered.segments.empty(), "a plain request thinks");
    if (!plain) return;
    const Text t = read(f, **plain, "I greet.</think>\n\nHello! \xF0\x9F\x98\x80", true);
    check(has(t.reasoning, "I greet.") && has(t.content, "Hello! \xF0\x9F\x98\x80") && t.calls.empty(), "thinking, then the answer");

    const auto quiet = chat(R"("reasoning_effort":"off")");
    check(quiet && !(*quiet)->thinking && (*quiet)->effort == "off", "effort off does not think");

    const std::string named = R"("tool_choice":{"type":"function","function":{"name":"read_file"}},)" + std::string(kTools);
    const auto now = chat(R"("reasoning_effort":"off",)" + named);
    check(now && !of(now).opening.empty() && (*now)->ids.size() > of(now).opening.size() &&
              std::ranges::equal((*now)->ids.last(of(now).opening.size()), of(now).opening) && !of(now).names,
          "a named call without thinking opens at the end of the prompt");
    if (now) {
        const Text c = read(f, **now, "<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>", true);
        check(c.calls == R"(read_file({"path":"a.txt"}))" && c.content.empty(), "and the reply has the whole call: " + c.calls);
        const Text cut = read(f, **now, "<parameter=path>\na.t", false);
        check(cut.calls.starts_with("read_file(") && cut.calls.ends_with("..."), "a reply cut inside its call says so");
    }
    const auto later = chat(named);
    check(later && (*later)->thinking && std::ranges::equal((*later)->after_thinking, of(later).opening) &&
              !of(later).opening.empty(), "with thinking the opening comes after it");
    const auto any = chat(R"("tool_choice":"required",)" + std::string(kTools));
    check(any && of(any).names && of(any).names->names().size() == 2, "a required call among several is held to their names");
    if (plain) {
        const auto free = chat(kTools);
        const Text c = free ? read(f, **free, "Hm.</think>\n\n<tool_call>\n<function=list_files>\n</function>\n</tool_call>", true)
                            : Text{};
        check(c.calls == "list_files({})", "a call the model makes by itself: " + c.calls);
    }

    const auto edit = chat(R"("prediction":{"type":"content","content":"int main() {}"})");
    check(edit && !of(edit).prediction.empty(), "the client's prediction is kept for the drafts");
    const auto numbered = f.chat(R"({"messages":[{"role":"user","content":"1\tint a;\n2\tint b;\n3\tint c;\nMake a diff."}]})", {});
    check(numbered && !of(numbered).unnumbered.empty() && !of(numbered).views.empty(), "so are other forms of the prompt");

    check(!f.chat("{", {}) && !f.chat(R"({"messages":[{"role":"nobody","content":"x"}]})", {}), "broken requests are refused");
    const auto picture = f.chat(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}]})", {});
    check(!picture && has(picture.error().message, "image 1 of the request"), "a picture the server did not take in is refused");
    const auto shown = f.chat(R"({"messages":[{"role":"user","content":"Hello"}]})", {.open_reply = false, .want_text = true});
    check(shown && !(*shown)->thinking && has((*shown)->text, "Hello"), "a prompt as text, without the opening of a reply");

    const auto raw = f.prompt("<|im_start|>x", true);
    const auto literal = f.prompt("<|im_start|>x", false);
    check(raw && literal && (*raw)->ids.size() == 2 && (*literal)->ids.size() > 2, "control tokens as tokens or as text");
    check(!f.prompt("", true) && !f.prompt("<|image_pad|>", true), "empty prompts and picture tokens are refused");
    const int32_t good[] = {1, 2, 3}, bad[] = {1, 248320};
    check(f.prompt(good) && !f.prompt(bad), "token ids are checked");
    check(f.special(kEndOfTurn) && !f.special(5) && f.token_bytes(kEndOfTurn) == "<|im_end|>", "control tokens have names");

    // the front serves many connections at once
    std::vector<std::thread> threads;
    std::vector<int> same(8);
    for (int& s : same)
        threads.emplace_back([&] {
            const auto p = chat(R"("tool_choice":"required",)" + std::string(kTools));
            s = p && std::ranges::equal((*p)->ids, (*any)->ids);
        });
    for (auto& th : threads) th.join();
    check(std::ranges::count(same, 1) == 8, "eight threads get the same prompt");
}

}  // namespace

int main() {
    const std::string model = qwen4_amd::model::dev_model_dir();
    gpus();
    folders(model);
    option_table(model);
    needs(model);
    const Options options(qwen4_amd::options());
    const Start start{.folder = model, .options = &options};
    const auto s = settings(start);
    const auto front = s ? QwenFront::open(start, *s) : std::unexpected(s.error());
    if (check(front.has_value(), "the front opens")) prompts(**front);
    else std::printf("%s\n", front.error().message.c_str());
    return result("kernel_tests");
}
