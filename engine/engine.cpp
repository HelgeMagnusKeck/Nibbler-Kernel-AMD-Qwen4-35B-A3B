// engine.cpp - the rounds (engine.h). Everything that touches the GPU is on one thread; the other threads leave requests
// and wishes in lists and read a copy of the status.
#include "engine/engine.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <format>
#include <optional>
#include <utility>

#include "sdk/sys/linux.h"

namespace qwen4_amd {

using namespace nibbler;

namespace {

constexpr int32_t kStride = 8192;        // a long prompt is remembered every so many tokens
constexpr int32_t kWorthMark = 256;      // fewer tokens are read again sooner than a snapshot is taken
constexpr int32_t kBesideWriting = 256;  // tokens of a prompt read between two rounds somebody watches
constexpr int32_t kFiller = 0;           // the token that fills a pass up; it is always taken back

double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void add(llama_batch_ext* batch, llama_seq_id slot, int32_t token, Place place, bool scores, int32_t state_row = -1) {
    const int32_t at = llama_batch_ext_add_token(batch, slot, token);
    llama_batch_ext_set_pos(batch, at, place.data());
    if (scores) llama_batch_ext_set_output_logits(batch, at, true);
    if (state_row >= 0) llama_batch_ext_set_embd_state_row(batch, at, state_row);
}

void add(llama_batch_ext* batch, llama_seq_id slot, const Picture& picture, int32_t token, Place place, int32_t state_row = -1) {
    constexpr size_t kWidth = 2048;
    const float* row = picture.rows->data() + static_cast<size_t>(token - picture.at) * kWidth;
    const int32_t at = llama_batch_ext_add_embd(batch, slot, {row, 1, kWidth});
    llama_batch_ext_set_pos(batch, at, place.data());
    if (state_row >= 0) llama_batch_ext_set_embd_state_row(batch, at, state_row);
}

}  // namespace

struct Rounds::Job {
    Job(Order o, Sink* to, int32_t vocab)
        : sink(to), order(std::move(o)), keys(order.tokens), reply(order.rules, vocab), prompt(static_cast<int32_t>(order.tokens.size())) {
        put_keys(keys, order.pictures);
        lookup.push(keys);
        lookup.set_side(order.prediction, order.unnumbered, order.views);
    }

    uint64_t id = 0;
    Sink* sink;
    Order order;
    std::vector<int32_t> keys;        // the prompt with keys in the pictures' places
    PromptLookup lookup;              // prompt and reply
    Reply reply;
    int32_t slot = -1;
    int32_t prompt, cached = 0, read = 0;
    std::optional<FinishReason> over;
    bool left = false;                // the server has cancelled it

    // the next round's
    int32_t next = -1;                // chosen, and not yet in the model
    std::vector<int32_t> drafts;      // what may come after it
    Drafts rule;
    Drafts::Choice choice;
    int32_t match = 0;                // of a copy: how much of the text before it is the same
    bool predicted = false;           // the copy is from the request's prediction
    // the last pass's
    int32_t base = 0;                 // tokens in the slot before it
    int32_t row = 0;                  // the first of its rows
    int32_t draft_at = 0;             // the draft layer has seen so many of the sequence's tokens
    // for the sink
    std::vector<int32_t> out;
    std::vector<float> own;
    std::vector<std::vector<NibAlternative>> top;

    int32_t drafted = 0, kept = 0, prediction_kept = 0, rounds = 0;
    Clock::time_point submitted = Clock::now(), started, read_end, latest;
    double first_token_s = -1;
    bool reading() const { return read < prompt; }
    double read_ms() const { return ms_between(started, reading() ? Clock::now() : read_end); }
};

// ---- the start and the end -------------------------------------------------------------------------------------------

Result<std::unique_ptr<Rounds>> Rounds::open(const Settings& s, ggml_backend_dev_t device, Turns* turns) {
    std::unique_ptr<Rounds> r(new Rounds(s));
    auto m = Loaded::open(s, device);
    if (!m) return std::unexpected(m.error());
    r->m_ = std::move(*m);
    r->turns_ = turns;
    r->cache_ = std::make_unique<Conversations>(*r->m_, s.slots, s.snapshots, s.ram_cache);
    r->sampler_ = std::make_unique<Sampler>(r->m_->vocab);
    r->jobs_.resize(static_cast<size_t>(s.slots));
    r->status_.context = s.context;
    r->status_.slots.resize(static_cast<size_t>(s.slots));
    NIBBLER_TRY(r->warm_up());
    r->thread_ = std::thread([p = r.get()] { p->loop(); });
    return r;
}

// The first pass of each size makes Vulkan build its programs; no request should wait for that.
Result<> Rounds::warm_up() {
    for (const int32_t n : {64, s_.longest_draft() + 1, 1}) {
        llama_batch_ext_clear(m_->batch.get());
        for (int32_t i = 0; i < n; ++i) add(m_->batch.get(), 0, 1000 + i, {i, i, i, 0}, i + 1 == n || n <= s_.longest_draft() + 1);
        if (!pass(m_->target.get(), m_->batch.get(), "the first pass of the model")) return fail(Fault::busy, "{}", broken_);
        (void)llama_get_logits_ith(m_->target.get(), n - 1);
        if (m_->draft) {
            llama_batch_ext_clear(m_->draft_batch.get());
            for (int32_t i = 1; i < std::max(n, 2); ++i) add(m_->draft_batch.get(), 0, 1000 + i, {i, i, i, 0}, i + 1 >= n, i - 1);
            if (!pass(m_->draft.get(), m_->draft_batch.get(), "the first pass of the draft layer")) return fail(Fault::busy, "{}", broken_);
            llama_synchronize(m_->draft.get());
        }
        cache_->forget(0);
    }
    return {};
}

Rounds::Rounds(const Settings& settings) : s_(settings) {}

Rounds::~Rounds() {
    {
        std::lock_guard lock(mutex_);
        quit_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) thread_.join();
}

// ---- the calls from other threads --------------------------------------------------------------------------------------

Result<uint64_t> Rounds::submit(Order order, Sink* sink) {
    // A pass is filled up with tokens that are taken back, and they need room too.
    const int32_t room = s_.context - kMostPass - static_cast<int32_t>(std::ssize(order.tokens));
    if (room < 1) return fail("the prompt has {} tokens, and with a context of {} it can have {}", order.tokens.size(), s_.context, s_.context - kMostPass - 1);
    if (order.tokens.empty()) return fail("the prompt is empty");
    if (order.rules.max_tokens < 1) return fail("max_tokens is {}: at least one token must be written", order.rules.max_tokens);
    order.rules.max_tokens = std::min(order.rules.max_tokens, room);
    auto job = std::make_unique<Job>(std::move(order), sink, m_->vocab);
    uint64_t id;
    {
        std::lock_guard lock(mutex_);
        if (failed_) return fail(Fault::broken, "the engine has stopped ({}): load the model again", broken_);
        id = job->id = ++last_id_;
        queue_.push_back(std::move(job));
        status_.queued = static_cast<int32_t>(queue_.size());
    }
    wake_.notify_all();
    return id;
}

void Rounds::cancel(uint64_t request) {
    {
        std::lock_guard lock(mutex_);
        cancelled_.push_back(request);
    }
    wake_.notify_all();
}

Status Rounds::status() const {
    std::lock_guard lock(mutex_);
    return status_;
}

EngineCounts Rounds::counts() const {
    std::lock_guard lock(mutex_);
    return counts_;
}

bool Rounds::run(const std::function<void()>& work) {
    Errand errand{.work = &work};
    std::unique_lock lock(mutex_);
    if (failed_ || quit_) return false;
    errands_.push_back(&errand);
    wake_.notify_all();
    errand_done_.wait(lock, [&] { return errand.done; });
    return errand.ran;
}

// ---- the thread ------------------------------------------------------------------------------------------------------

void Rounds::loop() {
    sys::name_thread("nibbler-qwen4");
    std::optional<Turn> turn;
    std::unique_lock lock(mutex_);
    for (;;) {
        for (const uint64_t id : std::exchange(cancelled_, {})) {
            for (auto& j : jobs_)
                if (j && j->id == id) j->left = true;
            for (auto& j : queue_)
                if (j->id == id) j->left = true;
        }
        Errand* errand = nullptr;
        if (!errands_.empty()) errand = errands_.front(), errands_.pop_front();
        const bool busy = errand || !queue_.empty() || std::ranges::any_of(jobs_, [](const auto& j) { return j != nullptr; });
        if (!busy) {
            if (turn) {
                lock.unlock();
                turn.reset();
                lock.lock();
                continue;
            }
            if (quit_) return;
            wake_.wait(lock);
            continue;
        }
        lock.unlock();
        if (!turn) turn.emplace(turns_);
        if (errand) {
            const bool good = broken_.empty();
            if (good) (*errand->work)();
            lock.lock();
            errand->ran = good, errand->done = true;
            errand_done_.notify_all();
            lock.unlock();
        }
        for (auto& j : jobs_)
            if (j && j->left) end(j, FinishReason::cancelled);
        lock.lock();
        admit(lock);
        lock.unlock();

        if (std::ranges::any_of(jobs_, [](const auto& j) { return j && !j->reading(); })) write_round();
        end_finished();
        for (size_t i = 0; i < jobs_.size() && broken_.empty(); ++i) {
            const size_t slot = (next_reader_ + i) % jobs_.size();
            if (!jobs_[slot] || !jobs_[slot]->reading()) continue;
            next_reader_ = slot + 1;
            read_round(*jobs_[slot]);
            break;
        }
        end_finished();
        if (!broken_.empty()) give_up(broken_);
        publish();
        turn->pass();
        lock.lock();
        ++status_.rounds;
    }
}

// Takes requests from the queue into free slots; a cancelled one goes without ever having one.
void Rounds::admit(std::unique_lock<std::mutex>& lock) {
    for (;;) {
        std::vector<int32_t> free;
        for (size_t i = 0; i < jobs_.size(); ++i)
            if (!jobs_[i]) free.push_back(static_cast<int32_t>(i));
        const auto it = std::ranges::find_if(queue_, [&](const auto& j) { return j->left || !free.empty(); });
        if (it == queue_.end()) return;
        std::unique_ptr<Job> job = std::move(*it);
        queue_.erase(it);
        lock.unlock();
        if (job->left) {
            end(job, FinishReason::cancelled);
        } else {
            job->started = Clock::now();
            const auto [slot, tokens] = cache_->enter(free, job->order.salt, job->keys, job->order.pictures, job->order.cache);
            job->slot = slot, job->cached = job->read = job->draft_at = tokens;
            job->sink->progress({job->prompt, job->cached, job->read, 0});
            jobs_[static_cast<size_t>(slot)] = std::move(job);
        }
        lock.lock();
    }
}

bool Rounds::pass(llama_context* context, llama_batch_ext* batch, const char* what) {
    try {
        const int32_t r = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (r == 0) return true;
        broken_ = std::format("{} failed with code {}", what, r);
    } catch (const std::exception& e) {   // Vulkan's: the driver was reset, the memory is full
        broken_ = std::format("{} failed: {}", what, e.what());
    }
    return false;
}

void Rounds::read_round(Job& job) {
    Conversation& c = cache_->in(job.slot);
    const auto& pictures = job.order.pictures;
    const bool beside = std::ranges::any_of(jobs_, [](const auto& j) { return j && !j->reading() && j->order.watched; });
    const int32_t from = job.read;
    int32_t to = std::min(job.prompt, from + (beside || (turns_ && turns_->wanted()) ? std::min(kBesideWriting, s_.chunk) : s_.chunk));

    // The part ends where it is worth remembering, and where a picture begins or ends.
    const int32_t remembered = c.snapshots.empty() ? 0 : c.snapshots.back().tokens;
    int32_t mark = -1;
    if (job.order.cache && s_.snapshots > 0) {
        const auto at = [&](int32_t m) {
            if (m > from && m <= to && m < job.prompt && m - remembered >= kWorthMark && (mark < 0 || m < mark)) mark = m;
        };
        for (const int32_t m : job.order.marks) at(m);
        const int32_t stride = (from / kStride + 1) * kStride;
        if (const Picture* p = picture_at(pictures, stride); !p || p->at == stride) at(stride);
        if (mark > 0) to = mark;
    }
    const Picture* picture = picture_at(pictures, from);
    if (picture) to = std::min(to, picture->end());
    else
        for (const Picture& p : pictures)
            if (p.at > from) {
                to = std::min(to, p.at);
                break;
            }

    llama_batch_ext_clear(m_->batch.get());
    for (int32_t i = from; i < to; ++i) {
        const Place place = place_of(pictures, i);
        if (picture) add(m_->batch.get(), job.slot, *picture, i, place);
        else add(m_->batch.get(), job.slot, job.order.tokens[static_cast<size_t>(i)], place, i + 1 == job.prompt);
    }
    if (!pass(m_->target.get(), m_->batch.get(), "a pass of the model over the prompt")) return;
    ++working_.passes;
    writers_ = 0;   // the next pass has another shape
    job.base = from, job.row = 0, job.read = to;
    c.tokens.insert(c.tokens.end(), job.keys.begin() + from, job.keys.begin() + to);
    if (picture && picture->end() == to) c.pictures.push_back({picture->at, picture->gh, picture->gw, picture->content, nullptr});
    if (m_->draft) {   // the first of these tokens needs the hidden state of the one before it
        if (c.hidden.empty()) c.hidden.assign(static_cast<size_t>(m_->width), 0.0f);
        llama_set_embeddings_nextn_rows(m_->target.get(), m_->rows + job.slot, 1, c.hidden.data());
    }
    if (!job.reading()) {
        llama_synchronize(m_->target.get());
        job.read_end = job.latest = Clock::now();
        take(job, to - from - 1);
    }
    Job* const one[] = {&job};
    draft_round(one);
    if (!broken_.empty()) return;
    if (m_->draft && (job.reading() || job.over)) llama_get_embeddings_nextn_rows(m_->target.get(), to - from - 1, 1, c.hidden.data());
    if (to == mark) cache_->remember(job.slot);
    if (job.reading()) llama_synchronize(m_->target.get());   // so that a cancel does not wait for parts already launched
    job.sink->progress({job.prompt, job.cached, job.read, job.read_ms()});
    deliver(job);
}

bool Rounds::take(Job& job, int32_t row) {
    const std::span<float> scores(llama_get_logits_ith(m_->target.get(), row), static_cast<size_t>(m_->vocab));
    if (scores.data() == nullptr) return broken_ = "a pass of the model left no scores", false;
    const int32_t wanted = job.order.rules.top_logprobs;
    if (wanted >= 0) sampler_->probabilities(scores, wanted, job.top.emplace_back()), job.own.push_back(0);
    // choose() changes the scores, and the token's own probability is the one before.
    if (wanted >= 0) scores_.assign(scores.begin(), scores.end());
    const int32_t id = job.reply.choose(scores, job.lookup.tokens(), *sampler_);
    if (wanted >= 0 && id >= 0) job.own.back() = sampler_->of(scores_, id);
    job.over = job.reply.push(id);
    if (id < 0) {
        if (wanted >= 0) job.top.pop_back(), job.own.pop_back();
        return false;
    }
    job.next = id;
    job.out.push_back(id);
    job.lookup.push(id);
    ++working_.written;
    return !job.over;
}

void Rounds::write_round() {
    std::vector<Job*> writing;
    for (const auto& j : jobs_)
        if (j && !j->reading() && !j->over) writing.push_back(j.get());
    if (writing.empty()) return;
    const int32_t size = std::min(size_.size(), kMostPass / static_cast<int32_t>(writing.size()));
    int32_t rows = 0;
    llama_batch_ext_clear(m_->batch.get());
    for (Job* j : writing) {
        // Another request may have begun to write since these were chosen.
        if (std::ssize(j->drafts) > size - 1) j->drafts.resize(static_cast<size_t>(size - 1));
        j->base = static_cast<int32_t>(cache_->in(j->slot).tokens.size());
        j->row = rows, rows += size;
        for (int32_t i = 0; i < size; ++i) {
            const int32_t token = i == 0 ? j->next : i <= std::ssize(j->drafts) ? j->drafts[static_cast<size_t>(i) - 1] : kFiller;
            add(m_->batch.get(), j->slot, token, place_of(j->order.pictures, j->base + i), true);
        }
    }
    const auto t0 = Clock::now();
    if (!pass(m_->target.get(), m_->batch.get(), "a pass of the model")) return;
    llama_synchronize(m_->target.get());
    const auto t1 = Clock::now();
    for (Job* j : writing) {
        Conversation& c = cache_->in(j->slot);
        c.tokens.push_back(j->next);
        const auto offered = static_cast<int32_t>(j->drafts.size());
        const bool forced = !j->reply.forced().empty();
        int32_t kept = 0;
        while (take(*j, j->row + kept) && kept < offered && j->drafts[static_cast<size_t>(kept)] == j->next) {
            c.tokens.push_back(j->next);
            ++kept;
        }
        if (!broken_.empty()) return;
        const bool refused = kept < offered && !j->over;
        if (!forced) j->rule.learn(j->choice, j->match, offered, kept, refused);
        if (offered > 0 && !forced) {
            j->drafted += offered, j->kept += kept;
            if (j->predicted) j->prediction_kept += kept;
            (j->choice.copy ? working_.copy_offered : working_.layer_offered) += offered;
            (j->choice.copy ? working_.copy_kept : working_.layer_kept) += kept;
        }
        ++j->rounds;
        if (1 + kept < size && !llama_memory_seq_rm(llama_get_memory(m_->target.get()), j->slot,
                                                   time_of(j->order.pictures, static_cast<int32_t>(c.tokens.size())), -1)) {
            broken_ = "the model could not take back a draft";
            return;
        }
    }
    const auto t2 = Clock::now();
    draft_round(writing);
    const auto t3 = Clock::now();
    ++working_.passes;
    working_.model_ms += ms_between(t0, t1), working_.choose_ms += ms_between(t1, t2), working_.draft_ms += ms_between(t2, t3);
    if (!broken_.empty()) return;
    for (Job* j : writing) {
        if (j->over && m_->draft)
            llama_get_embeddings_nextn_rows(m_->target.get(), j->row + static_cast<int32_t>(cache_->in(j->slot).tokens.size()) - j->base - 1, 1,
                                            cache_->in(j->slot).hidden.data());
        deliver(*j);
    }
}

void Rounds::choose_drafts(std::span<Job* const> jobs) {
    // What each could check, whatever the size of the pass.
    struct May {
        Job* job;
        std::span<const int32_t> forced, copy;
        PromptLookup::Match match;
        int32_t steps = 0;
    };
    std::vector<May> all;
    for (Job* j : jobs) {
        j->drafts.clear(), j->choice = {}, j->match = 0, j->predicted = false;
        if (j->reading() || j->over) continue;
        May may{.job = j, .forced = j->reply.forced(), .copy = {}, .match = {}};
        const auto room = static_cast<size_t>(j->reply.left() - 1);   // nobody wants more tokens than are left to write
        may.forced = may.forced.first(std::min(may.forced.size(), room));
        if (may.forced.empty()) {
            if (s_.copy > 0) may.match = j->lookup.find();
            if (may.match.length > 0) may.copy = j->lookup.proposal(may.match);
            size_t n = 0;   // up to a picture, which nobody can write
            while (n < may.copy.size() && may.copy[n] >= 0 && may.copy[n] < m_->vocab && n < std::min(static_cast<size_t>(s_.copy), room)) ++n;
            may.copy = may.copy.first(n);
            may.steps = m_->draft ? static_cast<int32_t>(std::min(static_cast<size_t>(s_.draft), room)) : 0;
        }
        all.push_back(may);
    }
    if (all.empty()) return;

    const auto writers = static_cast<int32_t>(std::ranges::count_if(jobs_, [](const auto& j) { return j && !j->reading() && !j->over; }));
    const auto choice = [&](const May& may, int32_t size) -> Drafts::Choice {
        if (!may.forced.empty()) {
            const int32_t n = std::min(static_cast<int32_t>(may.forced.size()), size - 1);
            return {.copy = false, .count = n, .tokens = 1.0 + n, .ms = 0};
        }
        const double ms = (pass_ms(size * writers) + (m_->draft ? kDraftPassMs : 0)) / writers;
        return may.job->rule.choose(may.match.length, static_cast<int32_t>(may.copy.size()), may.steps, size, ms);
    };
    // One request alone never has a pass of one token: its scores would be others, and with them now and then its text.
    const int32_t least = writers == 1 ? std::min(2, 1 + s_.longest_draft()) : 1;
    const int32_t most = std::max(least, std::min(1 + s_.longest_draft(), kMostPass / writers));
    std::vector<PassSize::Round> rounds;
    for (int32_t size = least; size <= most; ++size) {
        PassSize::Round& r = rounds.emplace_back(0.0, pass_ms(size * writers) + (m_->draft ? kDraftPassMs : 0));
        double drafting = 0;   // requests draft side by side
        for (const May& may : all) {
            const Drafts::Choice c = choice(may, size);
            r.tokens += c.tokens, drafting = std::max(drafting, c.ms);
        }
        r.ms += drafting;
    }
    // Behind a part of a prompt, and with another number of requests, the graph is a new one anyway.
    const bool anew = writers != writers_ || std::ranges::any_of(jobs_, [](const auto& j) { return j && j->reading(); });
    writers_ = writers;
    const int32_t size = size_.choose(rounds, least, anew);
    for (const May& may : all) {
        Job& j = *may.job;
        j.choice = choice(may, size);
        const auto n = static_cast<size_t>(j.choice.count);
        if (!may.forced.empty()) {
            j.drafts.assign(may.forced.begin(), may.forced.begin() + static_cast<ptrdiff_t>(n));
            j.choice.count = 0;   // the draft layer has nothing to add
        } else if (j.choice.copy) {
            j.match = may.match.length, j.predicted = may.match.side && !may.match.copy;
            j.drafts.assign(may.copy.begin(), may.copy.begin() + static_cast<ptrdiff_t>(n));
        }
    }
}

void Rounds::draft_round(std::span<Job* const> jobs) {
    struct Asked {
        Job* job;
        int32_t at;      // its row in the draft layer's last pass
    };
    choose_drafts(jobs);
    if (!m_->draft) return;
    std::vector<Asked> asked;
    int32_t rows = 0;
    llama_batch_ext* batch = m_->draft_batch.get();
    llama_batch_ext_clear(batch);
    for (Job* j : jobs) {
        const Conversation& c = cache_->in(j->slot);
        const auto& pictures = j->order.pictures;
        const auto there = static_cast<int32_t>(c.tokens.size());
        const bool goes_on = !j->reading() && !j->over;
        // What it has seen of drafts goes; what was kept comes again with the model's own hidden states.
        llama_memory_seq_rm(llama_get_memory(m_->draft.get()), j->slot, time_of(pictures, j->draft_at), -1);
        for (int32_t i = j->draft_at; i < there; ++i, ++rows) {
            const int32_t state = i == j->base ? m_->rows + j->slot : j->row + i - 1 - j->base;
            if (const Picture* p = picture_at(pictures, i)) add(batch, j->slot, *p, i, place_of(pictures, i), state);
            else add(batch, j->slot, c.tokens[static_cast<size_t>(i)], place_of(pictures, i), false, state);
        }
        j->draft_at = there;
        if (goes_on) {
            const bool ask = !j->choice.copy && j->choice.count > 0;
            if (ask) asked.push_back({j, rows});
            add(batch, j->slot, j->next, place_of(pictures, there), ask, j->row + there - 1 - j->base);
            ++j->draft_at, ++rows;
        }
    }
    if (rows == 0) return;
    llama_context* draft = m_->draft.get();
    if (!pass(draft, batch, "a pass of the draft layer")) return;
    ++working_.draft_passes;
    for (int32_t step = 1; !asked.empty(); ++step) {
        for (const Asked& a : asked) {
            const llama_token* first = llama_get_sampled_candidates_ith(draft, a.at);
            if (!first) {
                broken_ = "the draft layer proposed nothing";
                return;
            }
            a.job->drafts.push_back(first[0]);
        }
        std::erase_if(asked, [&](const Asked& a) { return a.job->choice.count <= step; });
        if (asked.empty()) return;
        // The next one goes on from the draft layer's own hidden state.
        llama_batch_ext_clear(batch);
        rows = 0;
        for (Asked& a : asked) {
            const float* hidden = llama_get_embeddings_nextn_ith(draft, a.at);
            const int32_t place = a.job->draft_at + step - 1;
            a.at = rows++;
            add(batch, a.job->slot, a.job->drafts.back(), place_of(a.job->order.pictures, place), true);
            llama_batch_ext_set_embd_state(batch, a.at, {hidden, 1, static_cast<size_t>(m_->width)});
        }
        if (!pass(draft, batch, "a pass of the draft layer")) return;
        ++working_.draft_passes;
    }
}

void Rounds::deliver(Job& job) {
    if (job.out.empty()) return;
    job.latest = Clock::now();
    if (job.first_token_s < 0) job.first_token_s = ms_between(job.submitted, job.latest) / 1000;
    info_.clear();
    for (size_t i = 0; i < job.own.size(); ++i) info_.push_back({job.own[i], job.top[i]});
    job.sink->tokens(job.out, info_);
    job.out.clear(), job.own.clear(), job.top.clear();
}

void Rounds::end_finished() {
    if (!broken_.empty()) return;
    for (auto& j : jobs_)
        if (j && j->over) end(j, *j->over, j->reply.error());
}

void Rounds::end(std::unique_ptr<Job>& at, FinishReason reason, std::string_view error) {
    const std::unique_ptr<Job> job = std::move(at);
    if (job->slot >= 0 && broken_.empty()) {
        const Conversation& c = cache_->in(job->slot);
        if (!job->order.cache) cache_->forget(job->slot);
        else if (m_->draft)
            llama_memory_seq_rm(llama_get_memory(m_->draft.get()), job->slot,
                                time_of(job->order.pictures, static_cast<int32_t>(c.tokens.size())), -1);
        // Where only a part of a picture was read there is no place to go on from.
        if (const Picture* p = picture_at(job->order.pictures, job->read); job->reading() && p && p->at < job->read) cache_->forget(job->slot);
    }
    Finish f;
    f.reason = reason, f.slot = job->slot;
    f.prompt_tokens = job->prompt, f.cached_tokens = job->cached;
    f.written = f.decoded = job->reply.written() - (reason == FinishReason::failed && job->reply.written() > 0 && !job->reply.error().empty());
    f.drafted = job->drafted, f.drafts_kept = job->kept, f.prediction_kept = job->prediction_kept;
    f.prompt_ms = job->slot < 0 ? 0 : job->read_ms();
    f.write_ms = f.written > 0 ? ms_between(job->read_end, job->latest) : 0;
    f.error = error;
    publish();   // whoever hears of the end finds the slot free
    job->sink->done(f);
}

// The GPU is not to be trusted any more: every request ends, and none is taken until the engine is made again.
void Rounds::give_up(std::string_view why) {
    std::deque<std::unique_ptr<Job>> waiting;
    {
        std::lock_guard lock(mutex_);
        failed_ = status_.failed = true;
        waiting.swap(queue_);
        for (Errand* e : errands_) e->done = true;
        errands_.clear();
    }
    errand_done_.notify_all();
    const std::string sentence = std::format("the engine has stopped: {}", why);
    for (auto& j : jobs_)
        if (j) end(j, FinishReason::failed, sentence);
    for (auto& j : waiting) end(j, FinishReason::failed, sentence);
}

void Rounds::publish() {
    working_.cache = cache_->counts(), working_.snapshots = cache_->snapshots(), working_.parked_bytes = cache_->parked_bytes();
    std::lock_guard lock(mutex_);
    counts_ = working_;
    Status& s = status_;
    s.queued = static_cast<int32_t>(queue_.size());
    s.conversations = cache_->kept();
    s.lookups = counts_.cache.lookups, s.hits = counts_.cache.hits, s.tokens_reused = counts_.cache.tokens_reused;
    s.evictions = counts_.cache.evictions;
    for (size_t i = 0; i < jobs_.size(); ++i) {
        Slot& to = s.slots[i];
        to = {};
        if (!jobs_[i]) continue;
        const Job& j = *jobs_[i];
        to.state = j.reading() ? SlotState::reading : SlotState::writing;
        to.request = j.id, to.prompt_tokens = j.prompt, to.read = j.read, to.cached = j.cached;
        to.written = j.reply.written(), to.max_tokens = j.order.rules.max_tokens;
        to.context_used = j.read + j.reply.written();
        to.drafted = j.drafted, to.drafts_kept = j.kept, to.first_token_s = j.first_token_s;
        if (j.reading()) to.read_ms = j.read_ms();
        else {
            to.prompt_ms = j.read_ms();
            to.tokens_per_s = static_cast<float>(j.reply.written() * 1000.0 / std::max(1.0, ms_between(j.read_end, j.latest)));
            to.tokens_per_round = static_cast<float>(j.reply.written()) / static_cast<float>(std::max(1, j.rounds));
        }
    }
}

}  // namespace qwen4_amd
