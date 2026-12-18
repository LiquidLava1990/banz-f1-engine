// test_dsv41_engram DATA_DIR [TABLE | -] [SCRATCH]: the 1214 engram host side (banz/dsv41_engram.hpp) against P6's
// oracle files, which the untouched engram.py (NgramHashState with P2's vendored tokenizers) and model.py's
// ParallelEngramEmbedding plus P2's act_quant port wrote (tests/engram_oracle.py). DATA_DIR holds
// engram_hash_tables.bin (the pack tool's), hash_cases.bin, rows_w1.bin and rows_w4.bin; TABLE is the pack's
// engram_host_table.bin ("-": the hash and element checks only); SCRATCH (default ".", CTest passes the build
// folder) takes the corrupt copy of the tables the crc check reads, never DATA_DIR.
#include "banz/dsv41_engram.hpp"
#include "dsv41_engram_cases.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace banz::dsv41;
namespace cases = banz::dsv41::engram_cases;

int g_checks = 0, g_fail = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

void test_tables(const EngramTables& t) {
    check(t.layers() == 2u && t.max_ngram == 4u && t.heads == 8u && t.cols() == 24u, "tables shape 2 x 4 x 8");
    check(t.compressed_vocab == 99092u && t.pad == 2 && t.token_map.size() == 129280u, "compressed vocab and pad");
    check(t.head_dim == 256u && t.row_bytes == 264u && t.width() == 6144u, "row layout 256 + 8");
    check(t.tables.size() == 2u && t.tables[0].rows == 384006168u && t.tables[1].rows == 384016682u,
          "rows per layer = config engram_num_embeddings");
    check(t.layer_index(14) == 1 && t.layer_index(1) == 0 && t.layer_index(2) == -1, "layer_index");
}

void test_corrupt(const std::string& dir, const std::string& scratch) {
    std::vector<uint8_t> blob;
    check(cases::read_file(dir + "/engram_hash_tables.bin", blob), "read tables bytes");
    blob[1000] ^= 1u;
    const std::string bad = scratch + "/dsv41_engram_corrupt_tables.bin";
    std::ofstream(bad, std::ios::binary).write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
    EngramTables t;
    std::string  err;
    const bool   ok = load_engram_tables(bad, t, &err);
    check(!ok && err.find("crc") != std::string::npos, "a flipped byte is refused by the crc: " + err);
    std::remove(bad.c_str());
}

size_t count_diff(const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
    size_t d = a.size() == b.size() ? 0u : a.size() + b.size();
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) d += a[i] != b[i];
    return d;
}

void test_hash_calls(const EngramTables& t, const std::vector<cases::HashCall>& calls) {
    NgramState state;
    uint32_t   seq = UINT32_MAX;
    for (const auto& c : calls) {
        if (c.seq != seq) state = NgramState{};
        seq = c.seq;
        check(state.seen == c.start, "seq " + std::to_string(c.seq) + " starts at " + std::to_string(c.start));
        std::vector<int64_t> ids(c.ids.size());
        std::string          err;
        const bool ok = engram_hash(t, state, c.tokens.data(), c.keep.empty() ? nullptr : c.keep.data(),
                                    c.tokens.size(), ids.data(), &err);
        check(ok, "hash call: " + err);
        const size_t d = count_diff(ids, c.ids);
        check(d == 0u, "seq " + std::to_string(c.seq) + " at " + std::to_string(c.start) + ": " + std::to_string(d) +
                           " of " + std::to_string(ids.size()) + " hash ids differ from engram.py");
    }
}

// Rebuilding the state from the history (prefix hit, rollback) gives each decode call's ids.
void test_state_at(const EngramTables& t, const std::vector<cases::HashCall>& calls) {
    std::vector<int64_t> hist;
    std::vector<uint8_t> keep;
    uint32_t             seq = UINT32_MAX;
    for (const auto& c : calls) {
        if (c.seq != seq) hist.clear(), keep.clear();
        seq = c.seq;
        NgramState  s;
        std::string err;
        check(engram_state_at(t, hist.data(), keep.data(), hist.size(), s, &err), "state_at: " + err);
        std::vector<int64_t> ids(c.ids.size());
        check(engram_hash(t, s, c.tokens.data(), c.keep.empty() ? nullptr : c.keep.data(), c.tokens.size(),
                          ids.data(), &err) && count_diff(ids, c.ids) == 0u,
              "state rebuilt at " + std::to_string(c.start) + " hashes like engram.py");
        hist.insert(hist.end(), c.tokens.begin(), c.tokens.end());
        for (size_t i = 0; i < c.tokens.size(); ++i) keep.push_back(c.keep.empty() ? 1u : c.keep[i]);
    }
}

void test_refusals(const EngramTables& t) {
    NgramState     s;
    int64_t        ids[48];
    std::string    err;
    const int64_t  big = 129280, neg = -5;
    check(!engram_hash(t, s, &big, nullptr, 1, ids, &err) && s.seen == 0u, "token 129280 refused: " + err);
    check(!engram_hash(t, s, &neg, nullptr, 1, ids, &err) && s.seen == 0u, "token -5 refused: " + err);
}

void test_elements() {
    check(engram_e4m3_value(0x7Eu) == 448.0f && engram_e4m3_value(0x01u) == std::ldexp(1.0f, -9) &&
              engram_e4m3_value(0x08u) == std::ldexp(1.0f, -6) && std::isnan(engram_e4m3_value(0x7Fu)),
          "E4M3 decode 448, 2^-9, 2^-6, NaN");
    check(f32_bits(engram_e4m3_value(0x80u)) == 0x80000000u, "E4M3 0x80 is -0.0");
    check(engram_e8m0_value(127u) == 1.0f && f32_bits(engram_e8m0_value(0u)) == 0x00400000u &&
              std::isnan(engram_e8m0_value(255u)),
          "E8M0 decode 1, 2^-127, NaN");
    check(engram_bf16(1.00390625f) == 0x3F80u && engram_bf16(1.01171875f) == 0x3F82u &&
              engram_bf16(std::nanf("")) == 0x7FC0u,
          "BF16 round half to even and the quiet NaN");
}

void test_blocks() {
    uint8_t  codes[32];
    uint16_t out[32];
    std::memset(codes, 0x01, 32);  // 2^-9 each
    engram_block(codes, 127u - 26u, false, out);  // 2^-35: under act_quant's 1e-4 floor, rounds to zero
    check(out[0] == 0u && out[31] == 0u, "a block below the 1e-4 amax floor fake quantizes to 0");
    engram_block(codes, 127u - 20u, false, out);  // 2^-29 stays on the grid
    check(out[0] == engram_bf16(std::ldexp(1.0f, -29)), "a 2^-29 block stays exact");
    std::memset(codes, 0x80, 32);
    engram_block(codes, 127u, false, out);
    check(out[0] == 0x8000u, "TP1 keeps -0.0");
    engram_block(codes, 127u, true, out);
    check(out[0] == 0x0000u, "TP > 1 makes -0.0 +0.0 (the all-reduce)");
}

void test_rows(const EngramHost& host, const std::vector<cases::HashCall>& calls, const std::string& dir) {
    std::vector<int64_t> ids;
    for (const auto& c : calls) {
        if (c.seq == 0u) ids.insert(ids.end(), c.ids.begin(), c.ids.end());
    }
    const EngramTables& t = host.tables();
    const size_t        n = ids.size() / (t.layers() * t.cols());
    for (uint32_t world : {1u, 4u}) {
        cases::Rows want;
        check(cases::read_rows(dir + "/rows_w" + std::to_string(world) + ".bin", want), "read rows file");
        check(want.tokens == n && want.layers == t.layers() && want.width == t.width(), "rows file shape");
        for (uint32_t li = 0; li < t.layers() && want.tokens == n; ++li) {
            std::vector<uint16_t> got(n * t.width()), got4(n * t.width());
            std::string           err;
            check(host.gather(li, ids.data(), n, world, 1u, got.data(), &err), "gather: " + err);
            check(host.gather(li, ids.data(), n, world, 4u, got4.data(), &err) && got4 == got, "4 threads equal 1");
            size_t d = 0;
            for (size_t i = 0; i < n; ++i) {
                const uint16_t* w = want.bf16.data() + (i * t.layers() + li) * t.width();
                d += std::memcmp(w, got.data() + i * t.width(), t.width() * 2u) != 0;
            }
            check(d == 0u, "world " + std::to_string(world) + " layer " + std::to_string(t.layer_ids[li]) + ": " +
                               std::to_string(d) + " of " + std::to_string(n) + " positions differ from model.py");
        }
    }
    std::vector<int64_t>  bad(ids.begin(), ids.begin() + t.layers() * t.cols());
    std::vector<uint16_t> out(t.width());
    std::string           err;
    bad[3] = int64_t(t.tables[0].rows);
    check(!host.gather(0u, bad.data(), 1u, 1u, 1u, out.data(), &err), "a row past the table is refused: " + err);
}

}  // namespace

// test_dsv41_engram DATA_DIR [TABLE_FILE | -]: the host table defaults to the tables' file name inside DATA_DIR;
// "-" runs the hash and element checks only and reports the row checks NOT-RUN.
int main(int argc, char** argv) {
    const std::string dir   = argc > 1 ? argv[1] : ".";
    const std::string table   = argc > 2 ? argv[2] : "";
    const std::string scratch = argc > 3 ? argv[3] : ".";
    const bool        rows  = table != "-";
    EngramHost        host;
    EngramTables      only;
    std::string       err;
    const bool        ok = rows ? host.open(dir + "/engram_hash_tables.bin", &err, table)
                                : load_engram_tables(dir + "/engram_hash_tables.bin", only, &err);
    if (!ok) {
        std::printf("FAIL open: %s\nRESULT: FAIL\n", err.c_str());
        return 1;
    }
    const EngramTables& t = rows ? host.tables() : only;
    test_tables(t);
    if (t.layers() == 0u || t.cols() == 0u || t.head_dim == 0u) {
        std::printf("FAIL the tables are empty\n%d checks, %d failed\nRESULT: FAIL\n", g_checks, g_fail + 1);
        return 1;
    }
    std::vector<cases::HashCall> calls;
    check(cases::read_hash_cases(dir + "/hash_cases.bin", size_t(t.layers()) * t.cols(), calls) && !calls.empty(),
          "read hash_cases.bin");
    test_corrupt(dir, scratch);
    test_hash_calls(t, calls);
    test_state_at(t, calls);
    test_refusals(t);
    test_elements();
    test_blocks();
    if (rows) test_rows(host, calls, dir);
    if (!rows) std::printf("rows: NOT-RUN (no host table given)\n");
    std::printf("%d checks, %d failed\nRESULT: %s\n", g_checks, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
