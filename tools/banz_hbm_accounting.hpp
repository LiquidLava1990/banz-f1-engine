#pragma once
#include <cmath>
#include <cstdio>
#include <string>

namespace banz::hbm {
inline constexpr double peak_gbs = 2450.0;

// The historical B1 convention is a throughput proxy, never a bus measurement.
// Retain it only where the original model and TP geometry apply.
inline std::string benchmark_fields(const char* key, double legacy_gb, unsigned batch,
                                    unsigned ranks, double step_ms) {
    char value[64] = "null", pct[64] = "null";
    if (batch == 1 && ranks && legacy_gb > 0 && std::isfinite(step_ms) && step_ms > 0) {
        const double rate = 1000 * legacy_gb / step_ms;
        if (std::isfinite(rate)) {
            std::snprintf(value, sizeof value, "%.10g", rate);
            std::snprintf(pct, sizeof pct, "%.10g", rate / (peak_gbs * ranks) * 100);
        }
    }
    return std::string("\"") + key + "\":" + value +
        ",\"bw_basis\":\"legacy_b1_proxy_only\",\"proxy_cluster_pct\":" + pct +
        ",\"cluster_peak_gbs\":" + std::to_string(2450u * ranks) +
        ",\"hbm_read_pct\":null,\"hbm_write_bytes\":null,\"hbm_counter_status\":\"unavailable\"";
}
}
