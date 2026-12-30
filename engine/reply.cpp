// reply.cpp - what comes next in a reply and when it is over (reply.h).
#include "engine/reply.h"

#include <algorithm>

namespace qwen4_amd {

using nibbler::FinishReason;
using nibbler::GrammarStart;

namespace {

constexpr int32_t kListed = 1024;   // up to so many allowed tokens come as a list
constexpr int32_t kCloseThinking[] = {kThinkClose};

}  // namespace

Reply::Reply(Rules rules, int32_t vocab)
    : rules_(std::move(rules)), thinking_(rules_.thinking), bits_(rules_.grammar ? (static_cast<size_t>(vocab) + 31) / 32 : 0) {
    waiting_ = thinking_;
    if (rules_.grammar && rules_.grammar_start == GrammarStart::reply) grammar_ = rules_.grammar->start();
    if (!waiting_) {
        if (rules_.names && rules_.names_now && !rules_.grammar) name_ = 0;
        answer_begins();
    }
}

void Reply::answer_begins() {
    waiting_ = false;
    if (rules_.grammar && !grammar_ && rules_.grammar_start == GrammarStart::after_thinking) grammar_ = rules_.grammar->start();
}

int32_t Reply::choose(std::span<float> scores, std::span<const int32_t> last, Sampler& sampler) {
    if (!forced().empty()) return forced().front();
    Allowed allowed;
    if (grammar_) {
        const int32_t n = grammar_->fill(bits_, list_, kListed);
        if (n == 0) return -1;
        if (n < 0) allowed.bits = bits_;
        else allowed.list = std::span(list_).first(static_cast<size_t>(n));
    } else if (name_ >= 0) {
        allowed.list = rules_.names->allowed(name_);
    }
    return sampler.choose(scores, rules_.sampling, last, static_cast<uint64_t>(written_), allowed);
}

std::optional<FinishReason> Reply::push(int32_t id) {
    const bool forced = !this->forced().empty();
    if (forced && ++forced_at_ == forced_.size()) forced_.clear(), forced_at_ = 0;
    ++written_;
    if (id < 0) return error_ = "the grammar allows no token here", FinishReason::failed;
    if (id == kEndOfTurn || id == kEndOfText || std::ranges::find(rules_.stop_ids, id) != rules_.stop_ids.end())
        return FinishReason::stop;
    if (grammar_) {
        if (!grammar_->accept(id)) return error_ = "the grammar does not accept a token it has allowed", FinishReason::failed;
        if (grammar_->done()) {
            if (rules_.grammar_start != GrammarStart::trigger) return FinishReason::stop;
            grammar_.reset();
        }
    }
    if (name_ >= 0) name_ = std::max(-1, rules_.names->next(name_, id));

    if (thinking_ && id == kThinkClose) {
        thinking_ = false;
        force(rules_.after_thinking);
        if (forced_.empty()) answer_begins();
    } else if (thinking_) {
        ++thought_, equal_ = id == latest_ ? equal_ + 1 : 1, latest_ = id;
        const bool too_long = rules_.think_budget > 0 && thought_ >= rules_.think_budget;
        const bool in_circles = rules_.think_loop > 0 && equal_ >= rules_.think_loop;
        if ((too_long || in_circles) && !wrapped_up_) {
            wrapped_up_ = true;
            // without room for the words the thinking just ends
            const bool words = too_long && written_ + std::ssize(rules_.wrap_up) < rules_.max_tokens;
            force(words ? std::span<const int32_t>(rules_.wrap_up) : kCloseThinking);
        }
    } else {
        if (waiting_ && forced && this->forced().empty()) {
            if (rules_.names && !rules_.grammar) name_ = 0;
            answer_begins();
        }
        if (rules_.grammar && !grammar_ && rules_.grammar_start == GrammarStart::trigger && id == rules_.grammar_trigger)
            grammar_ = rules_.grammar->start();
        if (id == kCallClose && rules_.one_call) return FinishReason::stop;
    }
    if (written_ >= rules_.max_tokens) return FinishReason::length;
    return std::nullopt;
}

}  // namespace qwen4_amd
