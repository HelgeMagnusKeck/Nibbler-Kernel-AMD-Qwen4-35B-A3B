// memory.cpp - the arithmetic of a start (memory.h). The constants are llama.cpp's allocations for this model, read off a
// dry run; a new version of llama.cpp may change them, and the test then says so.
#include "engine/memory.h"

#include <algorithm>
#include <array>
#include <charconv>

namespace qwen4_amd {

namespace {

constexpr double kMiB = 1 << 20;
constexpr int32_t kVocab = 248320;
constexpr uint64_t kStateRow = 8192 * sizeof(float);   // a token's hidden state, which the draft layer reads

// Bytes of one token's keys and values in one layer, and of its key in the attention's index.
uint64_t token_bytes(Precision p) {
    switch (p) {
    case Precision::q8: return 1088 + 272;
    case Precision::f16: return 2048 + 512;
    case Precision::q4: break;
    }
    return 576 + 144;
}

// MiB of work memory by the context of all slots together, for the steps 512, 1024 and 2048, and for the draft layer
// with its step of 256. Between two points it is a straight line.
struct Work {
    double tokens;
    std::array<double, 3> model;
    double draft;
};
constexpr Work kWork[] = {
    {0, {152, 304, 607}, 39},          {16384, {156, 310, 620}, 45},     {32768, {160, 319, 636}, 61},
    {65536, {209, 368, 702}, 98},      {131072, {348, 626, 1248}, 157},  {196608, {494, 885, 1802}, 222},
    {262144, {640, 1143, 2404}, 287},  {524288, {1242, 2240, 4269}, 547}, {1048576, {2522, 4433, 8538}, 1326},
};

double work_mib(double tokens, int32_t step, bool draft) {
    const size_t column = step <= 512 ? 0 : step <= 1024 ? 1 : 2;
    const auto at = [&](const Work& w) { return w.model[column] + (draft ? w.draft : 0); };
    size_t i = 1;
    while (i + 1 < std::size(kWork) && tokens > kWork[i].tokens) ++i;
    const Work &a = kWork[i - 1], &b = kWork[i];
    return at(a) + (at(b) - at(a)) * (tokens - a.tokens) / (b.tokens - a.tokens);
}

uint64_t bytes_of(double mib) { return static_cast<uint64_t>(mib * kMiB); }

// The layer of "blk.12.ffn_up_exps.weight" when its experts are meant; else -1.
int32_t layer_of_experts(std::string_view name) {
    if (!name.starts_with("blk.") || name.find("_exps.") == name.npos) return -1;
    int32_t layer = -1;
    std::from_chars(name.data() + 4, name.data() + name.size(), layer);
    return layer;
}

}  // namespace

Result<Memory> Memory::of(const Settings& s) {
    Memory m;
    m.s_ = s;
    for (const auto& part : s.files.parts) {
        const auto g = model::Gguf::open(part);
        if (!g) return std::unexpected(g.error());
        for (const model::Tensor& t : g->tensors()) {
            const std::string_view name = t.name;
            if (name == "per_layer_token_embd.weight" || name == "token_embd.weight") m.tables_ += t.bytes;
            else if (const int32_t layer = layer_of_experts(name); layer >= 0 && layer < s.cpu_layers) m.experts_ += t.bytes;
            else if (s.drafts() || !name.starts_with("blk.40.")) m.weights_ += t.bytes, m.largest_ = std::max(m.largest_, t.bytes);
        }
    }
    if (s.pictures == Pictures::gpu && !s.files.pictures.empty()) {
        const auto g = model::Gguf::open(s.files.pictures);
        if (!g) return std::unexpected(g.error());
        for (const model::Tensor& t : g->tensors()) m.pictures_ += t.bytes;
        m.pictures_ += picture_work(s.max_pixels);
    }
    return m;
}

uint64_t picture_work(int64_t max_pixels) { return bytes_of(2 + static_cast<double>(max_pixels) * 1.19e-4); }

uint64_t driver_work(int32_t step) { return bytes_of(80 + 0.0625 * step); }

// The search in the attention's index holds a score of 2 bytes for each token of the pass and each of the conversation.
// Keys and values in 8 or 16 bits are laid out anew in the same buffer, a layer at a time, which takes 2048 bytes per
// token. The model and the draft layer have a buffer each.
uint64_t reading_work(const Settings& s, int32_t context) {
    const auto row = [&](int32_t step) { return std::max(2 * step, s.precision == Precision::q4 ? 0 : 2048); };
    return static_cast<uint64_t>(context) * static_cast<uint64_t>(row(s.step) + (s.drafts() ? row(std::min(s.draft_step, s.step)) : 0));
}

Need Memory::need(int32_t context) const {
    const auto slots = static_cast<uint64_t>(s_.slots);
    const double tokens = static_cast<double>(context) * s_.slots;
    // Slots share the work memory in part.
    const double worked = static_cast<double>(context) * (1 + 0.5 * (s_.slots - 1));
    Need n;
    n.context = context;
    n.weights = weights_;
    // a slot's recurrent state, and the inputs of the tokens a round may take back
    n.state = bytes_of(5.3 + s_.slots * (63.1 + 1.679 * (s_.longest_draft() + 1)));
    if (s_.drafts()) n.state += kStateRow * (static_cast<uint64_t>(s_.chunk) + slots) + bytes_of(0.6);
    n.per_token = token_bytes(s_.precision) * (model::kFullAttention + (s_.drafts() ? 1 : 0));
    n.work = bytes_of(work_mib(worked, s_.step, s_.drafts()) + (s_.precision == Precision::f16 ? 12 : 0) +
                      (s_.cpu_layers > 0 ? 24 : 0)) + driver_work(s_.step) + reading_work(s_, context);
    n.pictures = pictures_;
    // What goes to the card or comes from it passes through one buffer, which stays as large as the largest piece was: a
    // tensor of the weights, or the model's part of a conversation that made room for another. Vulkan's backend copies
    // more than 1 GiB in several pieces.
    const uint64_t parked = std::min(std::min<uint64_t>(static_cast<uint64_t>(s_.ram_cache), 1 << 30),
                                     token_bytes(s_.precision) * model::kFullAttention * static_cast<uint64_t>(context) + bytes_of(77));
    const double steps = s_.step / 512.0;
    n.mapped = experts_ + std::max(largest_, parked) + bytes_of(38 + 19 * steps + 2.6e-4 * tokens * steps + (s_.drafts() ? 10 + 1.4e-4 * tokens : 0)) +
               slots * static_cast<uint64_t>(s_.longest_draft() + 1) * kVocab * sizeof(float);
    n.ram = tables_;
    return n;
}

int32_t Memory::largest(uint64_t card) const {
    const auto fits = [&](int32_t k) { return need(k * 1024).card(s_.slots) <= card; };
    int32_t low = 0, high = std::min(s_.files.max_context, kUsualContext) / 1024;
    if (fits(high)) return high * 1024;
    while (high - low > 1) {   // `low` fits or is 0, `high` does not fit
        const int32_t middle = (low + high) / 2;
        (fits(middle) ? low : high) = middle;
    }
    return low * 1024 < kLeastContext ? 0 : low * 1024;
}

}  // namespace qwen4_amd
