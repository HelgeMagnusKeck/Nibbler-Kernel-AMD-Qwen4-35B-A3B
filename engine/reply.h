// reply.h - the rules of one reply: which token comes next, given the model's scores, and what a token that has come
// changes. The end of a thinking that is too long, a demanded call's opening and name, grammars, and every way a reply
// ends are here. No GPU; one thread at a time.
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chat/call_names.h"
#include "engine/sampler.h"
#include "sdk/api/kernel.h"

namespace qwen4_amd {

inline constexpr int32_t kEndOfText = 248044, kEndOfTurn = 248046;   // both end a reply
inline constexpr int32_t kThinkOpen = 248068, kThinkClose = 248069;
inline constexpr int32_t kCallOpen = 248058, kCallClose = 248059;    // around a tool call

struct Rules {
    nibbler::Sampling sampling;
    std::vector<int32_t> stop_ids;
    int32_t max_tokens = 0;
    int32_t top_logprobs = -1;
    bool one_call = false;
    bool thinking = false;                 // the reply begins inside the thinking
    int32_t think_budget = 0, think_loop = 0;
    std::vector<int32_t> wrap_up;          // ends a thinking that is too long
    std::vector<int32_t> after_thinking;   // comes right after the thinking
    std::shared_ptr<const chat::CallNames> names;   // the names a demanded call may have; its opening comes before
    bool names_now = false;                // the prompt ends with that opening; else it is in after_thinking
    std::shared_ptr<const nibbler::Grammar> grammar;
    nibbler::GrammarStart grammar_start = nibbler::GrammarStart::reply;
    int32_t grammar_trigger = -1;
};

class Reply {
public:
    Reply(Rules rules, int32_t vocab);

    // The next token, from the model's scores, which are changed. `last`: prompt and reply so far. -1: none is allowed.
    int32_t choose(std::span<float> scores, std::span<const int32_t> last, Sampler& sampler);
    // Takes the token choose() gave. Says how the reply ends, if it does.
    std::optional<nibbler::FinishReason> push(int32_t id);
    // The tokens that come next whatever the model says.
    std::span<const int32_t> forced() const { return std::span(forced_).subspan(forced_at_); }

    int32_t written() const { return written_; }
    int32_t left() const { return rules_.max_tokens - written_; }
    bool thinking() const { return thinking_; }
    const Rules& rules() const { return rules_; }
    const std::string& error() const { return error_; }   // with FinishReason::failed

private:
    void force(std::span<const int32_t> ids) { forced_.assign(ids.begin(), ids.end()), forced_at_ = 0; }
    void answer_begins();   // the thinking and what must follow it are over

    Rules rules_;
    std::vector<int32_t> forced_;
    size_t forced_at_ = 0;
    int32_t written_ = 0, thought_ = 0, equal_ = 0, latest_ = -1;
    bool thinking_, wrapped_up_ = false, waiting_ = false;   // waiting_: the answer has not begun
    int32_t name_ = -1;                                      // the state in the names; -1: none is being written
    std::unique_ptr<nibbler::GrammarState> grammar_;
    std::vector<uint32_t> bits_;
    std::vector<int32_t> list_;
    std::string error_;
};

}  // namespace qwen4_amd
