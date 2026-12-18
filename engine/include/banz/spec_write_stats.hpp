#pragma once
// Write step counters for any decoder: for each step that writes reply tokens, the rows the card ran for the
// writing lanes (one per plain lane, guesses plus one per verifying lane, padding included) and the step time; for
// each lane in it, the guesses it verified and the tokens it wrote. Shared engine part (Qwen DFlash2 now, DeepSeek
// MTP later); the step(rows) times it gathers are what `spec_goodput.hpp` seeds its step time lines from.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace banz::spec {

enum class WritePath : uint8_t {
    kPlain     = 0,  // one token per lane, no guesses
    kSpecOne   = 1,  // one lane verifies guesses alone
    kSpecBatch = 2,  // several lanes verify guesses in one pass
    kFused     = 3,  // lanes write one token each inside a prompt read step
};
inline constexpr size_t kWritePathCount = 4u;

struct WritePathTotals {
    uint64_t steps   = 0u;
    uint64_t lanes   = 0u;
    uint64_t rows    = 0u;
    uint64_t guesses = 0u;
    uint64_t written = 0u;
    double   ms      = 0.0;
};

class WriteStepStats {
public:
    // One write step on `path` ran `rows` rows for its writing lanes in `ms`.
    void note_step(WritePath path, uint32_t rows, double ms) noexcept {
        WritePathTotals& t = at(path);
        ++t.steps;
        t.rows += rows;
        t.ms += (ms > 0.0) ? ms : 0.0;
    }
    // One lane of a step on `path` verified `guesses` guesses and wrote `written` tokens.
    void note_lane(WritePath path, uint32_t guesses, uint32_t written) noexcept {
        WritePathTotals& t = at(path);
        ++t.lanes;
        t.guesses += guesses;
        t.written += written;
    }
    // One step on `path` with a single writing lane (one chat verifying alone).
    void note_one_lane_step(WritePath path, uint32_t rows, uint32_t guesses, uint32_t written, double ms) noexcept {
        note_step(path, rows, ms);
        note_lane(path, guesses, written);
    }
    const WritePathTotals& path(WritePath p) const noexcept { return paths_[index(p)]; }
    // Writes "plain=S/L/R/G/W/MS spec1=... specB=... fused=..." (steps/lanes/rows/guesses/written/ms) into `out`.
    int format(char* out, size_t cap) const noexcept {
        static constexpr const char* kNames[kWritePathCount] = {"plain", "spec1", "specB", "fused"};
        size_t used = 0u;
        for (size_t i = 0u; i < kWritePathCount && used < cap; ++i) {
            const WritePathTotals& t = paths_[i];
            const int w = std::snprintf(out + used, cap - used, "%s%s=%llu/%llu/%llu/%llu/%llu/%.0f", i ? " " : "",
                                        kNames[i], (unsigned long long)t.steps, (unsigned long long)t.lanes,
                                        (unsigned long long)t.rows, (unsigned long long)t.guesses,
                                        (unsigned long long)t.written, t.ms);
            if (w < 0) return -1;
            used += size_t(w);
        }
        return int(used);
    }

private:
    static size_t index(WritePath p) noexcept {
        const auto i = static_cast<size_t>(p);
        return (i < kWritePathCount) ? i : 0u;
    }
    WritePathTotals& at(WritePath p) noexcept { return paths_[index(p)]; }
    std::array<WritePathTotals, kWritePathCount> paths_{};
};

}  // namespace banz::spec
