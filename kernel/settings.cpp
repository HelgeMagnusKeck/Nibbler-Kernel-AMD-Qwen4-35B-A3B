// settings.cpp - this kernel's options and the settings made from them (settings.h).
#include "kernel/settings.h"

#include <algorithm>
#include <filesystem>
#include <format>

#include "engine/drafts.h"
#include "engine/memory.h"
#include "media/media.h"

namespace qwen4_amd {

using namespace nibbler;

namespace {

constexpr OptionKind kFlag = OptionKind::flag, kInt = OptionKind::integer;

// An option without a default leaves the choice to the kernel; its help says what that is.
constexpr Option kOptions[] = {
    Option{"context", "context", "tokens one conversation may have, prompt and reply together (what fits, at most 262144)", kInt}
        .titled("Context length"),
    Option{"slots", "slots", "requests that run at the same time, 1 to 8; each has a context of its own", kInt, "1"}
        .titled("Requests at once"),
    Option{"file", "file", "the model's GGUF file, where the folder has several; of a split model the first part", OptionKind::text}
        .titled("Model file"),
    Option{"kv", "kv", "the precision of the conversations: q4 holds 1.9 times as many tokens as q8, 3.6 times as many as f16",
           OptionKind::choice, "q4", "q4|q8|f16", true}
        .titled("Precision of conversations"),
    Option{"cpu-layers", "cpuLayers", "layers whose experts stay in the system's memory, 0 to 40: for larger files, and slower", kInt, "0"}
        .titled("Layers on the processor"),

    Option{"draft", "draft", "tokens the model's draft layer may propose per round, 0 to 7", kInt, "5"}.titled("Longest draft"),
    Option{"copy", "copy", "tokens a round may copy from the conversation, 0 to 7", kInt, "7"}
        .titled("Longest copy"),
    Option{"step", "step", "tokens of a prompt the card reads at once; 1024 is 13 % faster and needs 200 to 800 MiB more",
           OptionKind::choice, "512", "512|1024|2048"}
        .titled("Tokens read at once"),

    Option{"snapshots", "snapshots", "points a conversation can go on from, 77 MiB of RAM each", kInt, "16"}.titled("Resume points"),
    Option{"ram-cache-mib", "ramCacheMib", "MiB of RAM for conversations that make room for others; 8 KiB per token", kInt, "2048"}
        .titled("RAM for conversations (MiB)"),

    Option{"vision", "vision", "where pictures are read: gpu takes 1.1 GiB of the card, cpu 12 times as long, off refuses them (gpu where it leaves 65536 tokens of context, else cpu)",
           OptionKind::choice, "", "gpu|cpu|off"}
        .titled("Pictures"),
    Option{"pictures-file", "picturesFile", "the picture encoder's file (the mmproj file in the model's folder or the one above)",
           OptionKind::path}
        .titled("File of the picture encoder"),
    Option{"image-max-pixels", "imageMaxPixels", "larger pictures are made smaller: 65536 to 4194304", kInt, "2097152"}
        .titled("Largest picture (pixels)"),
    Option{"image-cache-mib", "imageCacheMib", "MiB of RAM for pictures already read, 8 KiB per token", kInt, "512"}
        .titled("Memory for pictures (MiB)"),

    Option{"threads", "threads", "the processor's threads for what the card does not do (one per core)", kInt}
        .titled("Processor threads"),
    Option{"unknown-calls-as-text", "unknownCallsAsText",
           "a call to a function the request does not offer is part of the answer's text", kFlag, "off"}
        .titled("Unknown calls as text"),
};

}  // namespace

std::span<const Option> options() { return kOptions; }

Result<Settings> settings(const Start& start) {
    const Options& o = *start.options;
    std::string wrong;   // the first value out of its range
    const auto number = [&](std::string_view name, int64_t low, int64_t high) {
        const int64_t v = o.integer(name);
        if (wrong.empty() && (v < low || v > high)) wrong = std::format("{} is {}: {} to {} are possible", name, v, low, high);
        return v;
    };
    const auto small = [&](std::string_view name, int64_t low, int64_t high) { return static_cast<int32_t>(number(name, low, high)); };

    Settings s;
    const auto folder = model::path_of(start.folder);
    auto files = model::find_files(folder, o.text("file"));
    if (!files) return std::unexpected(files.error());
    s.files = std::move(*files);

    s.context = o.is_set("context") ? small("context", kLeastContext, s.files.max_context) / 256 * 256 : 0;
    s.slots = small("slots", 1, 8);
    const std::string_view kv = o.text("kv");
    s.precision = kv == "f16" ? Precision::f16 : kv == "q8" ? Precision::q8 : Precision::q4;
    s.cpu_layers = small("cpu-layers", 0, model::kLayers);
    s.draft = small("draft", 0, kMostPass - 1);
    s.copy = small("copy", 0, kMostPass - 1);
    s.step = o.text("step") == "2048" ? 2048 : o.text("step") == "1024" ? 1024 : 512;
    s.chunk = std::max(s.chunk, s.step);
    s.snapshots = small("snapshots", 0, 1024);
    s.ram_cache = number("ram-cache-mib", 0, 1 << 20) << 20;
    s.max_pixels = number("image-max-pixels", media::kImageMinPixels, 4'194'304);
    s.picture_cache = number("image-cache-mib", 0, 1 << 20) << 20;
    s.threads = o.is_set("threads") ? small("threads", 1, 256) : 0;
    if (!wrong.empty()) return fail("{}", wrong);
    if (!s.files.draft_layer) s.draft = 0;

    const std::string_view vision = o.text("vision");
    if (const std::string_view own = o.text("pictures-file"); !own.empty()) {
        s.files.pictures = model::path_of(own);
        std::error_code error;
        if (!std::filesystem::is_regular_file(s.files.pictures, error)) return fail("pictures-file: there is no file {}", own);
    }
    s.pictures = vision == "off" ? Pictures::off : vision == "cpu" ? Pictures::cpu : Pictures::gpu;
    s.pictures_open = vision.empty();
    if (s.files.pictures.empty()) {
        if (vision == "gpu" || vision == "cpu") return fail("{} has no picture encoder (an mmproj file for Qwen4-35B-A3B)", start.folder);
        s.pictures = Pictures::off;   // nobody has asked for it
    }
    return s;
}

}  // namespace qwen4_amd
