// sizes.cpp - the plan's arithmetic against what llama.cpp allocates, by dry runs with many settings. Needs the GPU's
// driver, but no memory.
//
// usage: qwen4_amd_sizes      (the model: NIBBLER_MODEL_DIR)
#include <algorithm>
#include <cstdio>
#include <vector>

#include "engine/loaded.h"
#include "engine/memory.h"
#include "gpu/gpu.h"
#include "src/llama-ext.h"
#include "tests/devdirs.h"

using namespace qwen4_amd;

int main() {
    llama_log_set([](ggml_log_level l, const char* t, void*) { if (l == GGML_LOG_LEVEL_ERROR) std::fputs(t, stderr); }, nullptr);
    if (auto d = gpu::kAmd.start(nullptr); !d) return std::fprintf(stderr, "%s\n", d.error().message.c_str()), 2;
    const auto files = model::find_files(model::path_of(model::dev_model_dir()));
    if (!files) return std::fprintf(stderr, "%s\n", files.error().message.c_str()), 2;

    std::vector<Settings> all;
    const auto add = [&](int32_t context, auto change) {
        Settings s;
        s.files = *files, s.context = context, s.pictures = Pictures::off;
        change(s);
        s.chunk = std::max(s.chunk, s.step);
        all.push_back(s);
    };
    for (const int32_t step : {512, 1024, 2048})
        for (const int32_t k : {4, 48, 64, 100, 128, 160, 256}) add(k * 1024, [&](Settings& s) { s.step = step; });
    for (const int32_t k : {16, 90, 200}) {
        add(k * 1024, [](Settings& s) { s.draft = 0; });
        add(k * 1024, [](Settings& s) { s.copy = 64; });
        add(k * 1024, [](Settings& s) { s.precision = Precision::q8; });
        add(k * 1024, [](Settings& s) { s.precision = Precision::f16; });
        add(k * 1024, [](Settings& s) { s.cpu_layers = 12; });
        add(k * 512, [](Settings& s) { s.slots = 2; });
        add(k * 256, [](Settings& s) { s.slots = 4; });
    }

    int failed = 0;
    double least = 1e9, most = -1e9;
    for (const Settings& s : all) {
        const auto memory = Memory::of(s);
        const auto l = Loaded::open(s, gpu::device(), true);
        if (!memory || !l) return std::fprintf(stderr, "%s\n", (!memory ? memory.error() : l.error()).message.c_str()), 1;
        uint64_t card = 0;
        for (llama_context* c : {(*l)->target.get(), (*l)->draft.get()}) {
            if (!c) continue;
            for (const auto& [type, m] : llama_get_memory_breakdown(c))
                if (ggml_backend_buft_get_device(type) == gpu::device() && !ggml_backend_buft_is_host(type))
                    card += m.context + m.compute + (c == (*l)->target.get() ? m.model : 0);
        }
        // The buffer of hidden states is not in llama.cpp's account.
        if (s.drafts()) card += uint64_t{8192} * 4 * static_cast<uint64_t>(s.chunk + s.slots);
        const double planned = static_cast<double>(memory->need(s.context).card(s.slots) - driver_work(s.step) - reading_work(s, s.context)) / 1048576;
        const double real = static_cast<double>(card) / 1048576, over = planned - real;
        least = std::min(least, over), most = std::max(most, over);
        const bool good = over >= -1 && over <= 200;
        failed += !good;
        if (!good || std::getenv("SIZES_ALL"))
            std::printf("%s context %6d slots %d step %4d draft %d copy %2d precision %d on the processor %2d: %.1f MiB planned, %.1f taken\n",
                        good ? "  " : "FAILED", s.context, s.slots, s.step, s.draft, s.copy, static_cast<int>(s.precision), s.cpu_layers,
                        planned, real);
    }
    std::printf("%zu settings, %d failed: the plan is %.1f to %.1f MiB above what is taken\n%s\n", all.size(), failed, least, most,
                failed ? "FAILED" : "PASS");
    return failed ? 1 : 0;
}
