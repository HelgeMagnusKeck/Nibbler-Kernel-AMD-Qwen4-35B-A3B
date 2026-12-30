// engine.h - the engine: a thread that reads prompts and writes replies in rounds, for as many requests at once as there
// are slots. A round is one pass of the model over every writing request's next token and drafts, or over a part of one
// prompt, and then the passes of the draft layer, which must see the model's hidden states before the next pass takes
// their place.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include "engine/conversations.h"
#include "engine/drafts.h"
#include "engine/loaded.h"
#include "engine/lookup.h"
#include "engine/reply.h"
#include "engine/settings.h"
#include "sdk/api/kernel.h"

namespace qwen4_amd {

// A request in the engine's words.
struct Order {
    std::vector<int32_t> tokens;           // the prompt
    std::vector<Picture> pictures;         // in it, with their rows
    std::vector<int32_t> marks;            // tokens before which a later request may differ, ascending
    std::vector<int32_t> prediction, unnumbered, views;   // texts to copy from (lookup.h)
    Rules rules;
    std::string salt;
    bool cache = true;
    bool watched = true;
};

struct EngineCounts {
    CacheCounts cache;
    int32_t snapshots = 0;
    int64_t parked_bytes = 0;
    int64_t passes = 0, draft_passes = 0;
    int64_t layer_offered = 0, layer_kept = 0, copy_offered = 0, copy_kept = 0;
    double model_ms = 0, draft_ms = 0, choose_ms = 0;     // of all writing rounds
    int64_t written = 0;
};

class Rounds {
public:
    static Result<std::unique_ptr<Rounds>> open(const Settings& settings, ggml_backend_dev_t device, nibbler::Turns* turns);
    // No request may be running.
    ~Rounds();
    Rounds(const Rounds&) = delete;
    Rounds& operator=(const Rounds&) = delete;

    // Any thread, all of these.
    Result<uint64_t> submit(Order order, nibbler::Sink* sink);
    void cancel(uint64_t request);
    nibbler::Status status() const;
    EngineCounts counts() const;
    // Runs `work` on the engine's thread between two rounds, in the engine's turn, and waits for its end. For what else
    // needs the GPU. False: the engine has stopped, and nothing was run.
    bool run(const std::function<void()>& work);
    const llama_model* model() const { return m_->model.get(); }

private:
    using Clock = std::chrono::steady_clock;
    struct Job;
    struct Errand {
        const std::function<void()>* work;
        bool done = false, ran = false;
    };

    explicit Rounds(const Settings& settings);
    Result<> warm_up();
    void loop();
    void admit(std::unique_lock<std::mutex>& lock);
    void read_round(Job& job);
    void write_round();
    // The passes of the draft layer behind every pass of the model: what was kept of it, and each writing request's next
    // token, for which it proposes the one after; then as many more as were chosen.
    void draft_round(std::span<Job* const> jobs);
    // Decides the size of the next pass and what each request checks in it. Copies are taken at once.
    void choose_drafts(std::span<Job* const> jobs);
    bool take(Job& job, int32_t row);         // the next token from a row of the last pass; false: the reply is over
    void deliver(Job& job);
    void leave(Job& job);                     // takes back what the last pass read too much of
    void end(std::unique_ptr<Job>& job, nibbler::FinishReason reason, std::string_view error = {});
    void end_finished();
    void give_up(std::string_view why);
    void publish();
    bool pass(llama_context* context, llama_batch_ext* batch, const char* what);

    Settings s_;
    nibbler::Turns* turns_ = nullptr;
    std::unique_ptr<Loaded> m_;
    std::unique_ptr<Conversations> cache_;
    std::unique_ptr<Sampler> sampler_;
    std::vector<std::unique_ptr<Job>> jobs_;  // by slot
    PassSize size_;                           // of the writing requests' passes
    int32_t writers_ = 0;                     // so many wrote in the last pass; 0: it was a prompt's
    size_t next_reader_ = 0;
    std::string broken_;                      // why the engine must stop; empty: it need not
    std::vector<nibbler::TokenInfo> info_;
    std::vector<float> scores_;

    mutable std::mutex mutex_;                // for everything below
    std::condition_variable wake_, errand_done_;
    std::deque<std::unique_ptr<Job>> queue_;
    std::deque<Errand*> errands_;
    std::vector<uint64_t> cancelled_;
    nibbler::Status status_;
    EngineCounts counts_, working_;           // working_ is the thread's own
    uint64_t last_id_ = 0;
    bool quit_ = false, failed_ = false;

    std::thread thread_;
};

}  // namespace qwen4_amd
