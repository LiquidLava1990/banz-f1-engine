#pragma once
// Load-time self-tuning (port plan V11-01, V112_DSV41_PORT_PLAN.md section 3): knob registry, Tier 1 calibration
// pickers and the per-copy cache, built on autotune_tier0.hpp.
//
// Answers never change. A knob is either
//   Exact       memory placement, scheduling or slot counts (answers identical by construction), or
//   GatedShape  a choice among graph shapes that already passed the C840 bit-exact gate. The spec lists those
//               shapes in `autotune.knobs.<name>.gated_candidates`; with no list the knob stays at its default.
// Dtypes, sampling, unpack paths and every other answer-changing lever are not knobs: a cache that names one is
// refused. BANZ_AUTOTUNE = off (default, nothing changes) | cache (use a fresh cache, never measure) | calibrate
// (use a fresh cache, else measure on an idle card and write one). A spec with `autotune.mode = fixed` wins.
// Pure CPU here: measurements arrive through `CalibrationProbes`, which the runner fills (see INTERFACE.md).

#include "banz/autotune_tier0.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace banz::autotune {

enum class KnobClass : uint8_t { Exact, GatedShape };

struct KnobDescriptor {
    std::string_view name;      // cache key and models/schema.json `autotune.knobs.<name>`
    std::string_view lever;     // runner lever (`--lever k=v`) or wrapper variable (upper case) it sets
    KnobClass        cls;
    int64_t          def;       // today's value; a knob left at its default is never emitted
    int64_t          lo;
    int64_t          hi;
    std::string_view measures;  // what Tier 1 measures to pick it
};

// Python mirror: tools/banz_forge_run.py parses this table; tools/test_banz_forge_run.py cross-checks it.
inline constexpr KnobDescriptor kKnobRegistry[] = {
    {"read_slice_rows", "prefill_interleave_slice", KnobClass::GatedShape, 256, 64, 4096,
     "prompt slice ms per candidate at the serving context, bounded by the decode stall budget"},
    {"dual_step_tokens", "mixed_piggyback_tokens", KnobClass::GatedShape, 512, 64, 4096,
     "mixed step ms fit a + b x prompt tokens, bounded by the decode stall budget"},
    {"draft_k", "mtp_draft_k", KnobClass::GatedShape, 2, 1, 4,
     "step ms at B x (k + 1) verify rows against expected accepted tokens"},
    {"ar_roce_min_bytes", "roce_min_bytes", KnobClass::GatedShape, 524288, 4096, 16777216,
     "all-reduce us, shared-memory vs RoCE, across payload bytes"},
    {"ar_two_shot_min_bytes", "split_half_min_bytes", KnobClass::GatedShape, 262144, 4096, 16777216,
     "all-reduce us, one-shot vs two-shot, across payload bytes"},
    {"moe_mme_min_rows", "moe_mme_min_tokens", KnobClass::GatedShape, 12, 1, 256,
     "MoE layer us, TPC streaming GEMV vs MME, across rows"},
    {"enqueue_ahead", "depth2_enqueue_ahead", KnobClass::Exact, 1, 0, 1,
     "step ms with and without enqueue-ahead at the planned lane count"},
    {"chain_slab_mib", "chain_slab_mib", KnobClass::Exact, 0, 0, 224,
     "SCAL command pool need after the measured peak"},
    {"max_seqs", "MAX_SEQS", KnobClass::Exact, 0, 1, 256, "HBM free after the measured peak workspace"},
    {"context_tokens", "KV_TOKS", KnobClass::Exact, 0, 1024, 1048576, "HBM free after the measured peak workspace"},
};

inline constexpr uint32_t kCacheSchema = 1u;
inline constexpr double   kDefaultDriftLimit = 0.10;  // a reference step more than 10% off marks the cache stale

const KnobDescriptor* find_knob(std::string_view name) noexcept;

using KnobValues       = std::map<std::string, int64_t>;
using GatedCandidates  = std::map<std::string, std::vector<int64_t>>;

// `knob=a,b,c` per line (the forge writes it from the spec's autotune block); unknown knobs are an error.
bool parse_gated_candidates(std::string_view text, GatedCandidates& out, std::string* err);

// Every key a registry knob, every value inside its bounds, every GatedShape value its default or gated.
bool validate_values(const KnobValues& values, const GatedCandidates& gated, std::string* why);

// ---- Pickers: pure functions over measured samples (x = rows, bytes or tokens; y = time).
struct Sample {
    int64_t x = 0;
    double  y = 0.0;
};

struct Line {
    double a = 0.0;  // intercept
    double b = 0.0;  // slope
    bool   ok = false;
};

Line fit_line(const std::vector<Sample>& s);

// Smallest measured x from which `b` is faster than `a` at every larger measured x; nullopt when it never is.
std::optional<int64_t> crossover(const std::vector<Sample>& a, const std::vector<Sample>& b);

// The gated candidate nearest to `x` (ties go to the larger); `def` when there are no candidates.
int64_t snap_to_gated(int64_t x, const std::vector<int64_t>& gated, int64_t def);

// Largest gated candidate whose cost stays within `budget`; `def` when none does or none is gated.
int64_t largest_within(const std::vector<int64_t>& gated, const std::function<double(int64_t)>& cost, double budget,
                       int64_t def);

// Draft length with the most expected accepted tokens per ms at `lanes` lanes, among gated k values.
int64_t pick_draft_k(const Line& step_ms_by_rows, uint32_t lanes, double accept_rate, const std::vector<int64_t>& gated,
                     int64_t def);

// ---- Tier 1 calibration.
enum class ArPath : uint8_t { Shm, Roce, OneShot, TwoShot };
enum class MoePath : uint8_t { TpcGemv, Mme };

struct CalibrationProbes {
    std::function<bool()>                              card_busy;            // true refuses Tier 1
    std::function<double(uint32_t rows, uint32_t ctx)> step_ms;              // decode step
    std::function<double(uint32_t rows, uint32_t ctx)> slice_ms;             // one prompt slice beside decode
    std::function<uint64_t()>                          hbm_free_after_peak;  // bytes, after the measured peak
    std::function<uint64_t()>                          scal_pool_need;       // bytes
    std::function<double(ArPath, uint64_t bytes)>      allreduce_us;
    std::function<double(MoePath, uint32_t rows)>      moe_layer_us;
    std::function<double(bool on, uint32_t lanes)>     enqueue_ahead_step_ms;
    std::function<double()>                            draft_accept_rate;    // 0..1, from the probe prompts
};

struct CalibrationPlan {
    std::vector<uint32_t> step_rows{1u, 2u, 4u, 8u, 16u, 32u};
    std::vector<uint64_t> ar_bytes{16384u, 65536u, 262144u, 524288u, 1048576u, 4194304u};
    std::vector<uint32_t> moe_rows{1u, 4u, 8u, 12u, 16u, 32u};
    uint32_t context_tokens   = 8192u;
    uint32_t lanes            = 16u;
    double   stall_budget     = 2.0;  // a prompt slice may take this many decode steps
    TierPolicy tiers{};
    uint64_t kv_bytes_per_token = 0u;
    uint64_t state_bytes_per_slot = 0u;
    bool     tensor_parallel  = false;  // all-reduce knobs only when TP >= 2
};

struct TuneResult {
    KnobValues                         values;
    std::map<std::string, std::string> evidence;
    double                             reference_step_ms = 0.0;  // step_ms(1, context) for the drift check
    std::string                        refusal;                  // empty on success
};

TuneResult calibrate(const CalibrationProbes& probes, const CalibrationPlan& plan, const GatedCandidates& gated);

// ---- Cache record: flat JSON, one field per line (`knob.<name>` values), written atomically.
struct CacheRecord {
    std::string key_text;
    uint32_t    schema = kCacheSchema;
    int64_t     created_unix = 0;
    double      reference_step_ms = 0.0;
    KnobValues  values;
};

std::string to_json(const CacheRecord& rec);
bool parse_cache(std::string_view text, CacheRecord& out, std::string* err);
bool write_cache_file(const std::string& path, const CacheRecord& rec, std::string* err);

// ---- Load-time resolution.
enum class Mode : uint8_t { Off, Cache, Calibrate };

Mode mode_from_env(const char* value) noexcept;  // null, "", "off", "0" or anything unknown -> Off

struct LoadContext {
    Mode            mode = Mode::Off;
    bool            spec_fixed = false;  // spec autotune.mode == "fixed"
    std::string     root;                // e.g. /mnt/fastmodels/banz-f1/autotune
    CopyKeyParts    key;
    GatedCandidates gated;
    int64_t         now_unix = 0;
    double          drift_limit = kDefaultDriftLimit;
};

struct Resolved {
    std::string source = "tier0";  // tier0 (runner defaults, nothing emitted) | cache | tier1
    KnobValues  values;            // only knobs that differ from their defaults
    std::string reason;            // why this source
    std::string log_line;          // "[AUTOTUNE] source=..."
};

Resolved resolve_at_load(const LoadContext& ctx, const CalibrationProbes* probes, const CalibrationPlan* plan);

// Runner arguments for the resolved values: `--lever <lever>=<v>` for levers, `<VAR>=<v>` for wrapper variables.
std::vector<std::string> lever_args(const KnobValues& values);

}  // namespace banz::autotune
