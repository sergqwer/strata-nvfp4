// This fork: which chat a parked conversation is, for the RAM conversation cache's eviction order and
// for side requests (an agent client's progress summaries of a running chat).  Token rules only, no device state.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::core {

/// The index of the last `turn` token in ids[0, end), or -1.
template<class Token>
int64_t chat_turn_before(const Token* ids, size_t end, int64_t turn) {
    for (size_t i = end; i-- > 0;)
        if ((int64_t) ids[i] == turn) return (int64_t) i;
    return -1;
}

/// A parked conversation's live tokens (its prompt and the reply it generated) end in an answer that called a tool: a
/// `tool` token after the last `turn` token.  1: the client comes back with the tool's result; 0: no call (a chat at
/// rest, a side request, a compaction's summary); -1: unknown (no turn token, or the token ids are not set).
template<class Token>
int chat_owes(const std::vector<Token>& ids, int64_t turn, int64_t tool) {
    if (turn < 0 || tool < 0) return -1;
    const int64_t t = chat_turn_before(ids.data(), ids.size(), turn);
    if (t < 0) return -1;
    for (size_t i = (size_t) t + 1; i < ids.size(); ++i)
        if ((int64_t) ids[i] == tool) return 1;
    return 0;
}

struct ChatSideRules {
    size_t side_max = 512;    ///< a side request puts in at most this many tokens
    size_t fuzz = 8;          ///< ... and this many after them may differ (the join changes a word's pieces)
    size_t msg_end = 5;       ///< a message "ends here" when the next turn token comes within this many tokens
};

/// Prompt `p` is a side request about the chat whose prompt is `c`: c with at most side_max tokens put in before its
/// answer header and nothing else changed - a turn of its own before the header, or text joined to the end of a
/// message (the last one, or an earlier one with the later turns after it).  serve/server.py's _side_of, token for
/// token.  Not one: another chat, the chat's own next turn (it goes on past the header) or a fork (it replaces text).
template<class P, class C>
bool chat_side_of(const P* p, size_t np, const C* c, size_t nc, int64_t turn, const ChatSideRules& r = {}) {
    if (turn < 0 || nc == 0 || np <= nc || np - nc > r.side_max) return false;
    const int64_t t = chat_turn_before(c, nc, turn);
    if (t <= 0) return false;
    size_t lo = 0;
    const size_t n = std::min(np, nc);
    while (lo < n && (int64_t) p[lo] == (int64_t) c[lo]) ++lo;
    if (lo < 2 || (int64_t) lo > t + 1) return false;
    const size_t rest = nc - lo;
    const size_t tail = rest - std::min(r.fuzz, rest);
    for (size_t i = 0; i < tail; ++i)
        if ((int64_t) p[np - tail + i] != (int64_t) c[nc - tail + i]) return false;
    if ((int64_t) lo == t + 1) return true;   // a turn of its own, where the chat's answer starts
    bool c_ends = false, p_ends = false;      // (the chat's message ends there and this one goes on with it)
    for (size_t i = lo; i < std::min(nc, lo + r.msg_end); ++i) c_ends = c_ends || (int64_t) c[i] == turn;
    for (size_t i = lo; i < std::min(np, lo + r.msg_end); ++i) p_ends = p_ends || (int64_t) p[i] == turn;
    if (!c_ends || p_ends) return false;
    return chat_turn_before(p, lo, turn) > 0;
}

template<class P, class C>
bool chat_side_of(const std::vector<P>& p, const std::vector<C>& c, size_t c_len, int64_t turn,
                  const ChatSideRules& r = {}) {
    if (c_len == 0 || c_len > c.size()) return false;
    return chat_side_of(p.data(), p.size(), c.data(), c_len, turn, r);
}

/// How many leading tokens two token lists share.
template<class A, class B>
size_t chat_agree(const std::vector<A>& a, const std::vector<B>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && (int64_t) a[i] == (int64_t) b[i]) ++i;
    return i;
}

/// `prompt` repeats `span` tokens in a row of `said` word for word: a client quotes an answer in the next
/// conversation it builds - a compaction's summary in the compacted chat (serve/server.py _quotes).
/// (`from`: only prompt[from, end) is searched - the part a prompt does not share with the one that got the answer:
/// an answer may itself quote that conversation's history.)
template<class P, class S>
bool chat_quotes(const std::vector<P>& prompt, const std::vector<S>& said, size_t span = 24, size_t from = 0) {
    if (span == 0 || said.size() < span || prompt.size() < from + span) return false;
    auto hash = [span](const auto* v) {
        uint64_t x = 1469598103934665603ull;
        for (size_t k = 0; k < span; ++k) x = (x ^ (uint64_t) (int64_t) v[k]) * 1099511628211ull;
        return x;
    };
    std::unordered_map<uint64_t, size_t> grams;   // hash -> a position in `said`
    for (size_t i = 0; i + span <= said.size(); ++i) grams.emplace(hash(said.data() + i), i);
    for (size_t i = from; i + span <= prompt.size(); ++i) {
        const auto it = grams.find(hash(prompt.data() + i));
        if (it == grams.end()) continue;
        bool same = true;
        for (size_t k = 0; k < span && same; ++k) same = (int64_t) prompt[i + k] == (int64_t) said[it->second + k];
        if (same) return true;
    }
    return false;
}

/// The eviction rank of a parked conversation (lower goes first): a chat at rest before one whose state is unknown,
/// and both before a chat that waits for a tool's result - the same order the batch slots are given away in
/// (serve/server.py pick_slot).
inline int chat_rank(int owes) { return owes == 0 ? 0 : owes < 0 ? 1 : 2; }

} // namespace strata::core
