// G03 workspace census (V111_GPU_GAP_SWEEP.md): the arenas a runner sizes on first use (union workspace, attention
// masks, plan scratch), by name and bytes. Runners reserve them at their caps at load, before the KV and index pools
// take the rest of HBM, and print one census line at boot and whenever the engine falls idle, so any arena that still
// grows after boot (and could take free HBM under the server's admission floor) shows by name.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::workspace {

class Census {
public:
    // Records an arena's bytes; a name seen before has its bytes replaced, keeping its place in the line.
    void add(const std::string& name, uint64_t bytes) {
        for (auto& e : entries_) {
            if (e.first == name) {
                e.second = bytes;
                return;
            }
        }
        entries_.emplace_back(name, bytes);
    }

    uint64_t bytes(const std::string& name) const noexcept {
        for (const auto& e : entries_) {
            if (e.first == name) return e.second;
        }
        return 0u;
    }

    size_t size() const noexcept { return entries_.size(); }

    uint64_t total() const noexcept {
        uint64_t t = 0u;
        for (const auto& e : entries_) t += e.second;
        return t;
    }

    // Bytes the arenas grew by since `boot` (an arena that shrank counts 0).
    uint64_t grown_since(const Census& boot) const noexcept {
        uint64_t g = 0u;
        for (const auto& e : entries_) {
            const uint64_t was = boot.bytes(e.first);
            if (e.second > was) g += e.second - was;
        }
        return g;
    }

    // "[HBM-CENSUS] at=<where> total_mib=<t> <name>=<mib> ..." with one decimal.
    std::string line(const std::string& where) const {
        std::string out = "[HBM-CENSUS] at=" + where + " total_mib=" + mib(total());
        for (const auto& e : entries_) out += " " + e.first + "=" + mib(e.second);
        return out;
    }

private:
    static std::string mib(uint64_t bytes) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f", double(bytes) / double(1u << 20));
        return buf;
    }

    std::vector<std::pair<std::string, uint64_t>> entries_;
};

} // namespace banz::workspace
