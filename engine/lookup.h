// lookup.h - drafts copied from the conversation: the longest recent match of the sequence's end (prompt and reply) in its
// own earlier text proposes the tokens that followed it there.
#pragma once

#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace qwen4_amd {

class PromptLookup {
public:
    static constexpr int kMaxMatch = 64;      // suffix lengths are counted up to this
    static constexpr int kMaxTries = 4096;    // earlier occurrences of the last token looked at (newest first), in the
                                              // sequence and, apart, in the side text: a large side text (the copies)
                                              // never uses up the prompt's tries

    void clear();
    void push(int32_t token);
    void push(std::span<const int32_t> tokens);
    std::span<const int32_t> tokens() const { return seq_; }
    // A side text (the request's prediction), set once right after the prompt: its places count as newer than the
    // prompt's and older than the tokens pushed after it, so the newest-first walk reaches it before the prompt's many
    // repeats of common tokens and ties go to it. A match never runs across its ends and proposes only its own next
    // tokens. It is not part of tokens(): the sequence stays prompt + written.
    // copies: more side text, older than the prediction (the prompt's line-numbered file views without their numbers,
    // tokenized by the front): pieces separated by kPieceEnd; a match never runs across a piece's ends either.
    // views: copies too, after them (the prompt's lines as a diff writes them, its text JSON-escaped), but a match in
    // them is taken only when it is longer than every match elsewhere: their text differs from the prompt's at every
    // line start or escape, so on a tie the prompt's copy goes on further, and a reply that is no diff (no JSON) is
    // never drafted from them.
    static constexpr int32_t kPieceEnd = -1;
    void set_side(std::span<const int32_t> side, std::span<const int32_t> copies = {},
                  std::span<const int32_t> views = {});

    // The longest suffix of the sequence that also ends at an earlier position j (newest j on ties), and the tokens
    // that followed it there: seq[j + 1 .. n - 1] (avail of them; they may overlap the suffix itself), or with `side`,
    // side[j + 1 .. the end of its piece].
    struct Match {
        int length = 0;    // 0: the last token never occurred before
        int start = 0;     // index of the first proposed token (in the side text when `side`)
        int avail = 0;
        bool side = false; // found in the side text
        bool copy = false; // found in the copies (side is true too)
    };
    Match find() const;
    // The tokens a match proposes (avail of them).
    std::span<const int32_t> proposal(const Match& m) const {
        const std::vector<int32_t>& v = m.side ? side_ : seq_;
        return std::span<const int32_t>(v).subspan(static_cast<size_t>(m.start), static_cast<size_t>(m.avail));
    }

private:
    // Places are indices into seq_ (>= 0) or side places k coded as -2 - k; -1: none.
    std::vector<int32_t> seq_;
    std::vector<int32_t> prev_;                   // previous place with the same token, -1 if none
    std::vector<int32_t> side_;
    std::vector<int32_t> side_prev_;              // the same for the side text's places
    std::vector<int32_t> side_ends_;              // each side piece's end (index of its kPieceEnd, or the size), ascending
    int32_t views_begin_ = 0;                     // side places from this to copies_end_ are the views'
    int32_t copies_end_ = 0;                      // side places below this are the copies'
    std::unordered_map<int32_t, int32_t> behind_side_;   // token -> its newest prompt place behind the side's places
    std::unordered_map<int32_t, int32_t> last_;   // token -> its newest place
};

}  // namespace qwen4_amd
