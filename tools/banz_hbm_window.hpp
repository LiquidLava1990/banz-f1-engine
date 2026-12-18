#pragma once
#include "banz_hbm_accounting.hpp"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <istream>
#include <sstream>
#include <vector>

namespace banz::hbm {
// One common, isolated end-to-end interval. Each rank supplies unwrapped,
// monotonic counters and a reset generation at both endpoints.
struct Window {
    struct Rank { double reads, writes, useful, elapsed_ms; };
    std::vector<Rank> ranks;
    double wall_ms = 0, reads = 0, writes = 0, useful = 0, slowest_ms = 0;
    double capacity() const { return peak_gbs * 1e6 * wall_ms * ranks.size(); }
    double read_pct() const { return 100 * reads / capacity(); }
    double bus_pct() const { return 100 * (reads+writes) / capacity(); }
    double useful_pct() const { return 100 * useful / capacity(); }
    double useful_target_ms(double fraction) const {
        return useful / (fraction * peak_gbs * 1e6 * ranks.size());
    }
    double useful_excess_bytes(const Rank& r, double fraction) const {
        return std::max(0.0, r.reads + r.writes - useful / (fraction * ranks.size()));
    }
    double read_target_ms() const { return reads / (0.90 * peak_gbs * 1e6 * ranks.size()); }
    // Fixed total reads. Each rank gets the same bus budget over the target window.
    double rank_budget_bytes() const { return reads / (0.90 * ranks.size()); }
    double excess_bytes(const Rank& r) const {
        return std::max(0.0, r.reads + r.writes - rank_budget_bytes());
    }
    double read_ceiling_pct() const {
        const double floor = traffic_floor_ms();
        return floor > 0 ? 100 * reads / (floor * peak_gbs * 1e6 * ranks.size()) : 0;
    }
    double traffic_floor_ms() const {
        double largest = 0;
        for (auto& r : ranks) largest = std::max(largest, r.reads+r.writes);
        return largest / (peak_gbs * 1e6);
    }
};
inline bool load_window(std::istream& stream, Window& output) {
    output = {};
    Window w;
    std::string line;
    unsigned nr = 0, seen = 0;
    uint64_t begin = 0, end = 0;
    while (std::getline(stream, line)) {
        if (line.empty() || line[0]=='#') continue;
        std::istringstream row(line);
        auto number = [&](auto& n) {
            std::string s;
            if (!(row >> s)) return false;
            auto last = s.data()+s.size();
            auto result = std::from_chars(s.data(), last, n);
            return result.ec == std::errc{} && result.ptr == last;
        };
        std::string extra;
        if (!nr) {
            if (!number(nr) || !nr || nr>8 || !number(begin) || !number(end) ||
                begin>=end || row>>extra) return false;
            w.wall_ms=double(end-begin)/1e6;
            w.ranks.resize(nr);
            continue;
        }
        unsigned id;
        uint64_t finish, gen0, gen1, unit, r0, r1, w0, w1, useful;
        if (!number(id) || id>=nr || (seen & (1u<<id)) || !number(finish) ||
            finish<=begin || finish>end || !number(gen0) || !number(gen1) || gen0!=gen1 ||
            !number(unit) || !unit || !number(r0) || !number(r1) || r1<r0 ||
            !number(w0) || !number(w1) || w1<w0 || !number(useful) || !useful || row>>extra)
            return false;
        seen |= 1u<<id;
        auto& rank = w.ranks[id];
        rank = {double(r1-r0)*unit, double(w1-w0)*unit, double(useful), double(finish-begin)/1e6};
        if (rank.reads+rank.writes > peak_gbs*1e6*w.wall_ms) return false;
        w.reads+=rank.reads;
        w.writes+=rank.writes;
        w.useful+=rank.useful;
        w.slowest_ms=std::max(w.slowest_ms,rank.elapsed_ms);
    }
    if (stream.bad() || !nr || seen!=(1u<<nr)-1) return false;
    output=std::move(w);
    return true;
}
}
