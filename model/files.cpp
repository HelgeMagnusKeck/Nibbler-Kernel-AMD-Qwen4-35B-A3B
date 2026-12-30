// files.cpp - finding the model in a folder (files.h).
#include "model/files.h"

#include <algorithm>
#include <format>

namespace qwen4_amd::model {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kArchitecture = "qwen4exp";

// "x-00001-of-00003.gguf" is part 1 of 3; the other parts have the same name but for the number.
Result<std::vector<fs::path>> parts_of(const fs::path& first, int64_t count) {
    std::vector<fs::path> parts{first};
    if (count <= 1) return parts;
    const std::string name = text_of(first.filename());
    const std::string tail = std::format("-00001-of-{:05}.gguf", count);
    if (!name.ends_with(tail)) return fail("{} is the first of {} parts, but its name does not end in {}", name, count, tail);
    for (int64_t i = 2; i <= count; ++i) {
        const std::string part = std::format("{}-{:05}-of-{:05}.gguf", name.substr(0, name.size() - tail.size()), i, count);
        parts.push_back(first.parent_path() / path_of(part));
        std::error_code error;
        if (!fs::is_regular_file(parts.back(), error)) return fail("the model is not complete: {} is missing", part);
    }
    return parts;
}

std::vector<fs::path> ggufs_in(const fs::path& folder) {
    std::vector<fs::path> names;
    std::error_code error;
    for (const auto& entry : fs::directory_iterator(folder, error))
        if (entry.path().extension() == ".gguf") names.push_back(entry.path());
    std::ranges::sort(names);
    return names;
}

bool reads_pictures(const Gguf& g) {
    return g.text("general.architecture") == "clip" && g.integer("clip.vision.projection_dim") == 2048;
}

}  // namespace

fs::path path_of(std::string_view utf8) { return fs::path(std::u8string(utf8.begin(), utf8.end())); }
std::string text_of(const fs::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

Result<Files> find_files(const fs::path& folder, std::string_view file, bool any) {
    const std::vector<fs::path> names = ggufs_in(folder);
    if (names.empty()) return fail("{} has no GGUF file", text_of(folder));

    Files found;
    std::vector<fs::path> models;
    std::string other;   // what else is there, for the sentence
    for (const fs::path& name : names) {
        const auto g = Gguf::open(name);
        if (!g) {
            other = g.error().message;
            continue;
        }
        const std::string_view arch = g->text("general.architecture");
        if (found.pictures.empty() && reads_pictures(*g)) found.pictures = name;
        // The later parts of a split model name no architecture. A drafter in a file of its own has only the draft layer.
        const bool whole = std::ranges::any_of(g->tensors(), [](const Tensor& t) { return t.name.starts_with("blk.0."); });
        if (arch == kArchitecture && whole) {
            if (file.empty() || text_of(name.filename()) == file) models.push_back(name);
        } else if (!arch.empty() && arch != "clip") {
            other = std::format("{} is a '{}'", text_of(name.filename()), arch);
        }
    }
    if (models.empty() && !file.empty()) return fail("{} has no Qwen4 model named {}", text_of(folder), file);
    if (models.empty()) return fail("no GGUF file here is a '{}' model{}{}", kArchitecture, other.empty() ? "" : ": ", other);
    if (models.size() > 1 && !any)
        return fail("{} has several Qwen4 models ({} and {}): name one with --file, or give each a folder of its own",
                    text_of(folder), text_of(models[0].filename()), text_of(models[1].filename()));

    const auto g = Gguf::open(models[0]);
    if (!g) return std::unexpected(g.error());
    const int64_t drafts = g->integer("qwen4exp.nextn_predict_layers");
    if (g->integer("qwen4exp.block_count") - drafts != kLayers || g->integer("qwen4exp.embedding_length") != 2048 ||
        g->integer("qwen4exp.expert_count") != 256)
        return fail("this kernel runs Qwen4-35B-A3B; {} has another size", text_of(models[0].filename()));
    auto parts = parts_of(models[0], g->integer("split.count", 1));
    if (!parts) return std::unexpected(parts.error());
    found.parts = std::move(*parts);
    found.max_context = static_cast<int32_t>(g->integer("qwen4exp.context_length"));
    found.draft_layer = drafts > 0;
    // Several sizes of one model, each in a folder of its own, can share the encoder.
    if (const fs::path here = folder.lexically_normal(); found.pictures.empty())
        for (const fs::path& name : ggufs_in((here.has_filename() ? here : here.parent_path()).parent_path()))
            if (const auto other_file = Gguf::open(name); other_file && reads_pictures(*other_file)) {
                found.pictures = name;
                break;
            }
    return found;
}

}  // namespace qwen4_amd::model
