// files.h - which files of a folder are the model, and whether it is Qwen4-35B-A3B. A model is one GGUF file or the parts
// of a split one; the picture encoder ("mmproj") is a file of its own beside it. Reads headers only.
#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include "model/gguf.h"
#include "names.h"

namespace qwen4_amd::model {

inline constexpr int kLayers = 40;             // of the model itself; one more is its draft layer
inline constexpr int kFullAttention = 10;      // of these, layers with keys and values; the others keep a recurrent state

struct Files {
    std::vector<std::filesystem::path> parts;  // the model, in order
    std::filesystem::path pictures;            // the picture encoder, here or in the folder above; empty: there is none
    int32_t max_context = 0;                   // tokens the model was made for
    bool draft_layer = false;                  // the files have the model's own draft layer
};

// A path from the text the interface uses (UTF-8), and back.
std::filesystem::path path_of(std::string_view utf8);
std::string text_of(const std::filesystem::path& path);

// Looks for the model in `folder`. `file` names one of several there; empty: there must be only one, unless `any` of them
// will do. The error is a sentence for the user.
Result<Files> find_files(const std::filesystem::path& folder, std::string_view file = {}, bool any = false);

}  // namespace qwen4_amd::model
