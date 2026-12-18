// Lossless speculative verify for sampled chats, any lane count, plus the per-lane guess budget (port plan items
// V11-06 and V11-07). Shared engine part: GLM and Qwen runners feed it their own target rows; no model constants live
// here.
//
// Verify (chain): guess d_j was drawn from the guesser's row q_j. It is kept with probability min(1, p_j(d_j) / q_j(d_j));
// on the first rejection the next token is drawn from renorm(max(0, p_j - q_j)); after every guess is kept one more
// token is drawn from p_n. The written tokens then follow p exactly whatever q is. An empty q row set means a
// deterministic guesser (q one-hot on d_j): kept with p_j(d_j), a rejection draws from p_j without d_j. A guess the
// guesser gave no mass (q_j(d_j) = 0) is dropped and the token is drawn from p_j. Greedy p rows (temperature 0) are
// one-hot, so the result is the greedy chain bit for bit, whatever the draws.
//
// Draws: counter based Philox-4x32-10 keyed by the chat's seed, with the position, the stream and the lane in the
// counter (same round function as kernels/src/batched_sampler_penalty_bf16.c), so the card and the host make the same
// uniforms from (seed, lane, position) alone and no draw state crosses the bus.
//
// Stops: the verify does not look for end tokens. The caller cuts the written tokens at the first end token; the
// tokens before it keep the exact distribution.
#pragma once

#include "banz/spec_goodput.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace banz::spec {

// The chat's sampler settings, applied the same way to the target rows p and the guesser rows q.
struct SampleShape {
    float   temperature = 0.0f; // <= 1e-6 or not finite: greedy (one-hot on the best logit, lowest id on ties)
    int32_t top_k       = 0;    // <= 0: off
    float   top_p       = 1.0f; // in (0, 1): nucleus cut

    bool greedy() const noexcept;
};

// Probabilities over a candidate set, best first.
struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<double>  probs;

    double prob_of(int32_t tok) const noexcept;
    void   clear() noexcept;
};

// softmax(logit / temperature) over the finite candidates, cut to top_k then to top_p, renormalized. Greedy shape
// gives one-hot. Empty `out` when no candidate is finite or the spans differ in length.
void shape_dist(std::span<const int32_t> ids, std::span<const float> logits, const SampleShape& shape,
                SparseDist& out);

// One id drawn from `d` with uniform `u` in [0, 1); -1 when `d` has no positive mass.
int32_t draw_from(const SparseDist& d, double u) noexcept;

// Philox-4x32-10 (Salmon et al. 2011), 10 rounds.
std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr, std::array<uint32_t, 2> key) noexcept;

// Separate streams so the guesser's draws and the verify draws at one position never share a value.
enum class DrawStream : uint32_t { kDraft = 1u, kVerify = 2u };

// One chat's draw key: its sampler seed and a stable lane id (request id bits, not the batch slot).
struct DrawKey {
    uint64_t seed = 0u;
    uint32_t lane = 0u;
};

// Two 53-bit uniforms in [0, 1) for `position` (the chat's written count plus the guess index) on `stream`.
struct UniformPair {
    double a = 0.0;
    double b = 0.0;
};
UniformPair lane_uniforms(const DrawKey& key, uint64_t position, DrawStream stream) noexcept;

// Result of one chain verify: `kept` guesses in order, then `next` (rejection draw or extra draw from p_n).
struct ChainResult {
    uint32_t kept = 0u;
    int32_t  next = -1; // -1 only when a needed p row has no mass or the inputs are inconsistent
};

// `p_rows` holds n + 1 shaped target rows (row j is the target after j kept guesses), `drafts` holds n guesses and
// `q_rows` is empty (deterministic guesser) or holds n shaped guesser rows. `base_pos` is the chat's written count.
ChainResult verify_chain(std::span<const SparseDist> p_rows, std::span<const SparseDist> q_rows,
                         std::span<const int32_t> drafts, const DrawKey& key, uint64_t base_pos) noexcept;

// A guesser's low rank pair tables (the DFlash2 selector codebooks as floats, token major [vocab][rank]).
struct PairTables {
    const float* pred  = nullptr;
    const float* succ  = nullptr;
    uint32_t     rank  = 0u;
    uint32_t     vocab = 0u;

    bool ready() const noexcept { return pred != nullptr && succ != nullptr && rank > 0u && vocab > 0u; }
    bool has(int32_t tok) const noexcept { return tok >= 0 && uint32_t(tok) < vocab; }
};

// One lane's guess rows: row s holds `k_in` candidate ids (-1 for none), their unary logits and one projection row of
// `rank` values.
struct WalkRows {
    const int32_t* ids   = nullptr;
    const float*   unary = nullptr;
    const float*   proj  = nullptr;
    uint32_t       k_in  = 0u;
};

// The guesser's walk, drawn instead of argmax so its q rows can go to `verify_chain`: row s scores each candidate as
// its unary logit plus the pair score (pred[prev] * proj_s) . succ[cand] against the guess before it (0 when prev is
// not a token), shapes the scores like the chat's sampler into q_s and draws guess s from q_s on the draft stream at
// base_pos + s. Fills `guesses` and one q row per guess and returns the count drawn; it stops at a row with no valid
// candidate or when `guesses` is full. A greedy shape gives the argmax walk with one-hot q rows.
uint32_t draw_walk(const PairTables& t, const WalkRows& rows, uint32_t steps, int32_t anchor, const SampleShape& shape,
                   const DrawKey& key, uint64_t base_pos, std::span<int32_t> guesses, std::vector<SparseDist>& q_rows);

// Total verify row counts (lanes plus guesses) a step may take, so command buffers are built for a few shapes only.
// Parses "8,16,32"; sorted, duplicates dropped; any malformed or zero entry gives no buckets.
std::vector<uint32_t> parse_row_buckets(const char* text);

// Default row buckets when BANZ_SPEC_ROW_BUCKETS is unset.
std::vector<uint32_t> default_row_buckets();

// Guess counts per lane for one step and the verify rows they fill (padding included).
struct LanePlan {
    std::vector<uint32_t> ks;
    uint32_t              rows          = 0u;
    double                tokens_per_ms = 0.0;
};

// Picks the bucket (or the plain step of one row per lane) with the most expected written tokens per ms on `line`,
// the step time of this lane count over extra rows. Inside a bucket the rows are already paid, so each extra row goes
// to the lane whose next guess is likeliest kept (accept^(k+1)), each lane up to its cap. Lanes that lose stay at 0.
// With an unknown line every lane gets its cap, padded to the smallest bucket that holds it (today's behavior).
LanePlan plan_lane_budget(const StepTimeLine& line, std::span<const double> accepts,
                          std::span<const uint32_t> caps, std::span<const uint32_t> buckets);

} // namespace banz::spec
