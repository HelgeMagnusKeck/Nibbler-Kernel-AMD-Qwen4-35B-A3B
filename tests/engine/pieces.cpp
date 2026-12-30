// pieces.cpp - what the pieces of a round cost: a pass of the model by its number of tokens, bringing the scores back, a
// pass of the draft layer. For whoever changes the round.
//
// usage: qwen4_amd_pieces <longest draft> <context> [<step>] [<q4|q8|f16>] [<slots>]     (the model: NIBBLER_MODEL_DIR)
// With several slots: passes over some of them at once.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "engine/loaded.h"
#include "tests/devdirs.h"

using namespace qwen4_amd;
using Clock = std::chrono::steady_clock;

int main(int argc, char** argv) {
    Settings s;
    auto files = model::find_files(model::path_of(model::dev_model_dir()));
    if (!files) return std::fprintf(stderr, "%s\n", files.error().message.c_str()), 2;
    s.files = *files, s.chunk = 2048;   // the prompt below goes in at once
    s.copy = argc > 1 ? std::atoi(argv[1]) : 16;
    s.context = argc > 2 ? std::atoi(argv[2]) : 16384;
    s.step = argc > 3 ? std::atoi(argv[3]) : s.step;
    if (argc > 4) s.precision = argv[4][1] == '8' ? Precision::q8 : argv[4][0] == 'f' ? Precision::f16 : Precision::q4;
    s.slots = argc > 5 ? std::atoi(argv[5]) : 1;
    const auto used = [] {   // of the card's memory, by all programs
        double bytes = 0;
        for (const char* f : {"/sys/class/drm/card0/device/mem_info_vram_used", "/sys/class/drm/card1/device/mem_info_vram_used"})
            if (std::FILE* in = std::fopen(f, "r")) {
                if (std::fscanf(in, "%lf", &bytes) != 1) bytes = 0;
                std::fclose(in);
            }
        return bytes / 1048576;
    };
    const double before_start = used();
    if (!std::getenv("PIECES_LOG")) llama_log_set([](ggml_log_level l, const char* t, void*) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) std::fputs(t, stderr); }, nullptr);
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) return std::fprintf(stderr, "no GPU\n"), 2;
    auto l = Loaded::open(s, gpu);
    if (!l) return std::fprintf(stderr, "%s\n", l.error().message.c_str()), 1;
    Loaded& m = **l;
    llama_memory_t memory = llama_get_memory(m.target.get());

    int32_t pos = 0;
    const auto pass = [&](int32_t n, int32_t outputs) {
        llama_batch_ext_clear(m.batch.get());
        for (int32_t i = 0; i < n; ++i) {
            const int32_t at = llama_batch_ext_add_token(m.batch.get(), 0, 1000 + (pos + i) * 7 % 5000);
            const llama_pos p = pos + i;
            llama_batch_ext_set_pos(m.batch.get(), at, &p);
            if (i >= n - outputs) llama_batch_ext_set_output_logits(m.batch.get(), at, true);
        }
        const int32_t r = llama_process(m.target.get(), LLAMA_PROCESS_TYPE_DECODE, m.batch.get());
        if (r) std::printf("the pass failed: %d\n", r), std::exit(1);
        pos += n;
    };
    const auto draft = [&](int32_t n) {   // the last n tokens of the target's last batch, the last one with a proposal
        llama_batch_ext_clear(m.draft_batch.get());
        for (int32_t i = 0; i < n; ++i) {
            const int32_t at = llama_batch_ext_add_token(m.draft_batch.get(), 0, 1000 + i);
            const llama_pos p = pos - n + i;
            llama_batch_ext_set_pos(m.draft_batch.get(), at, &p);
            llama_batch_ext_set_embd_state_row(m.draft_batch.get(), at, i);
            if (i == n - 1) llama_batch_ext_set_output_logits(m.draft_batch.get(), at, true);
        }
        const int32_t r = llama_process(m.draft.get(), LLAMA_PROCESS_TYPE_DECODE, m.draft_batch.get());
        if (r) std::printf("the draft pass failed: %d\n", r), std::exit(1);
    };
    const auto ms = [](Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto middle = [](std::vector<double> v) { std::ranges::sort(v); return v[v.size() / 2]; };

    if (s.slots > 1) {
        std::vector<int32_t> at(static_cast<size_t>(s.slots));
        const auto together = [&](int32_t slots, int32_t n, bool scores) {
            llama_batch_ext_clear(m.batch.get());
            for (int32_t slot = 0; slot < slots; ++slot)
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t row = llama_batch_ext_add_token(m.batch.get(), slot, 1000 + i * 7);
                    const llama_pos p = at[static_cast<size_t>(slot)]++;
                    llama_batch_ext_set_pos(m.batch.get(), row, &p);
                    if (scores) llama_batch_ext_set_output_logits(m.batch.get(), row, true);
                }
            if (llama_process(m.target.get(), LLAMA_PROCESS_TYPE_DECODE, m.batch.get())) std::printf("the pass failed\n"), std::exit(1);
            llama_synchronize(m.target.get());
        };
        together(s.slots, 64, false);
        for (int32_t slots = 1; slots <= s.slots; ++slots)
            for (const int32_t n : {1, 2, 3, 4, 6, 8}) {
                std::vector<double> run;
                for (int i = 0; i < 12; ++i) {
                    const auto t = Clock::now();
                    together(slots, n, true);
                    run.push_back(ms(t));
                }
                std::printf("  %d slots with %d tokens each: %.2f ms\n", slots, n, middle(run));
            }
        return 0;
    }

    pass(1024, 1), llama_synchronize(m.target.get());
    auto t0 = Clock::now();
    pass(2048, 1), llama_synchronize(m.target.get());
    std::printf("longest draft %d, context %d, step %d\n  2048 tokens of a prompt: %.1f ms\n", s.longest_draft(), s.context, s.step, ms(t0));
    std::printf("  the card's memory: %.0f MiB more than before; a snapshot: %.1f MiB\n", used() - before_start,
                static_cast<double>(llama_state_seq_get_size_ext(m.target.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) / 1048576);
    if (std::getenv("PIECES_SHORT")) return 0;
    for (const int32_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 17, 33, 65}) {
        if (n > s.longest_draft() + 1) break;
        std::vector<double> run, scores, first, removed, changed, draft_changed;
        volatile float sum = 0;
        for (int i = 0; i < 15; ++i) {
            const int32_t before = pos;
            auto t = Clock::now();
            pass(n, n), llama_synchronize(m.target.get());
            run.push_back(ms(t)), t = Clock::now();
            for (int32_t k = 0; k < n; ++k) {
                const float* x = llama_get_logits_ith(m.target.get(), k);
                float best = x[0];
                for (int32_t v = 1; v < m.vocab; ++v) best = std::max(best, x[v]);
                sum = sum + best;
            }
            scores.push_back(ms(t)), t = Clock::now();
            if (m.draft) {
                llama_memory_seq_rm(llama_get_memory(m.draft.get()), 0, before, -1);
                draft(n);
                (void)llama_get_sampled_candidates_ith(m.draft.get(), n - 1);
                first.push_back(ms(t));
            }
            t = Clock::now();
            if (n > 1 && !llama_memory_seq_rm(memory, 0, before + 1, -1)) std::printf("nothing was taken back\n");
            else if (n > 1) pos = before + 1;
            removed.push_back(ms(t));
        }
        // The same behind a pass of another size: llama.cpp keeps its graph only for passes of equal size.
        for (int i = 0; i < 15; ++i) {
            const int32_t other = n > 2 ? n - 1 : n + 1;
            for (const int32_t k : {other, n}) {
                const int32_t before = pos;
                auto t = Clock::now();
                pass(k, k), llama_synchronize(m.target.get());
                if (k == n) changed.push_back(ms(t));
                if (m.draft) {
                    t = Clock::now();
                    llama_memory_seq_rm(llama_get_memory(m.draft.get()), 0, before, -1);
                    draft(k);
                    (void)llama_get_sampled_candidates_ith(m.draft.get(), k - 1);
                    if (k == n) draft_changed.push_back(ms(t));
                }
                pos = before + 1;   // the first token of a pass cannot be taken back
                if (k > 1 && !llama_memory_seq_rm(memory, 0, pos, -1)) std::printf("nothing was taken back\n");
            }
        }
        std::printf("  %2d tokens: pass %.2f ms, behind another size %.2f; draft layer %.2f ms, behind another size %.2f; best score of each %.2f ms, "
                    "taking back %.3f ms\n", n, middle(run), middle(changed), first.empty() ? 0.0 : middle(first),
                    draft_changed.empty() ? 0.0 : middle(draft_changed), middle(scores), middle(removed));
    }
    return 0;
}
