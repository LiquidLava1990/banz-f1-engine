// Shared helpers for engine tests that read spec files and edit their JSON text.
#pragma once

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace spec_text {

inline int g_failed = 0;

inline void check(bool cond, const std::string& what) {
    std::printf("%s %s\n", cond ? "[PASS]" : "[FAIL]", what.c_str());
    if (!cond) ++g_failed;
}

inline bool has(const std::vector<std::string>& items, const std::string& item) {
    return std::find(items.begin(), items.end(), item) != items.end();
}

inline std::string read_text(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Inserts `fragment` right after the first '{' that follows `anchor` (the root '{' when anchor is empty).
inline std::string insert_after_brace(const std::string& text, const std::string& anchor,
                                      const std::string& fragment) {
    const size_t from = anchor.empty() ? 0u : text.find(anchor);
    if (from == std::string::npos) return std::string();
    const size_t brace = text.find('{', from);
    if (brace == std::string::npos) return std::string();
    return text.substr(0, brace + 1) + fragment + text.substr(brace + 1);
}

inline bool any_error_names(const std::vector<std::string>& errors, const std::string& key) {
    for (const auto& e : errors) {
        if (e.find(key) != std::string::npos) return true;
    }
    return false;
}

}  // namespace spec_text
