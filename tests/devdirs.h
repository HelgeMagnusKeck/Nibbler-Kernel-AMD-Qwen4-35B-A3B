// devdirs.h - where the tests find the model: NIBBLER_MODEL_DIR names a folder with its GGUF files. The kernel never reads
// the variable: a server names the folder.
#pragma once

#include <cstdlib>
#include <string>

#include "model/files.h"
#include "text/tokenizer.h"

namespace qwen4_amd::model {

inline std::string dev_model_dir() {
    const char* dir = std::getenv("NIBBLER_MODEL_DIR");
    return dir != nullptr && *dir != '\0' ? std::string(dir) : std::string("NIBBLER_MODEL_DIR is not set");
}

// The tokenizer of the model in `folder`. False, with the reason in *error.
inline bool dev_tokenizer(const std::string& folder, text::Tokenizer& tokenizer, std::string* error) {
    const auto files = find_files(path_of(folder));
    if (!files) return *error = files.error().message, false;
    const auto g = Gguf::open(files->parts[0], Gguf::Lists::read);
    if (!g) return *error = g.error().message, false;
    return tokenizer.load(g->texts("tokenizer.ggml.tokens"), error);
}

}  // namespace qwen4_amd::model
