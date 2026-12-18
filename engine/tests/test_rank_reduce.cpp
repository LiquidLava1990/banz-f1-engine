// CTest test_rank_reduce (e2 HANDOFF C3): the rank order all-reduce of the DeepSeek 1214 parity runs sums like P2's
// golden (rank order, rounded to the tensor dtype after each add) across one thread per rank, and the driver's
// collective callback reduces a plan's X buffer through it. No card.
#include "banz/dsv41_driver.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/runtime_patch.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace act = banz::act;
using banz::ReduceDtype;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint32_t kWorld   = 4u;
constexpr uint64_t kArenaVa = 0x0000004000000000ull;

uint16_t bf(float f) { return banz::patch::f32_to_bf16_rtne(f); }
float    fl(uint16_t b) { return banz::patch::bf16_to_f32(b); }

// 1 then three half ulps of 1: in rank order every add ties back to 1 (even); summed the other way they round up.
void check_order() {
    const std::array<uint16_t, 4> b16 = {bf(1.0f), bf(0.00390625f), bf(0.00390625f), bf(0.00390625f)};
    const std::array<float, 4>    f32 = {1.0f, 5.9604645e-08f, 5.9604645e-08f, 5.9604645e-08f};
    std::vector<const void*>      fb, ff;
    for (size_t r = 0; r < 4u; ++r) {
        fb.push_back(&b16[r]);
        ff.push_back(&f32[r]);
    }
    const std::vector<const void*> rb(fb.rbegin(), fb.rend()), rf(ff.rbegin(), ff.rend());
    uint16_t a = 0u, b = 0u;
    float    c = 0.0f, d = 0.0f;
    banz::rank_order_sum(fb, &a, 1u, ReduceDtype::Bf16);
    banz::rank_order_sum(rb, &b, 1u, ReduceDtype::Bf16);
    banz::rank_order_sum(ff, &c, 1u, ReduceDtype::Fp32);
    banz::rank_order_sum(rf, &d, 1u, ReduceDtype::Fp32);
    check(fl(a) == 1.0f && fl(b) == 1.015625f, "BF16 sums in rank order, rounded after each add");
    check(c == 1.0f && d == 1.0000002384185791f, "FP32 sums in rank order, rounded after each add");
}

// Every rank's thread calls with its buffer; `bytes_of` gives each rank's byte count. True per rank on success.
std::array<bool, kWorld> run_ranks(banz::RankOrderReduce& red, std::array<std::array<float, 3>, kWorld>& d,
                                   const std::array<size_t, kWorld>& bytes_of) {
    std::array<bool, kWorld> ok{};
    std::vector<std::thread> t;
    for (uint32_t r = 0; r < kWorld; ++r) {
        t.emplace_back([&, r] {
            std::string e;
            ok[r] = red.all_reduce(r, d[r].data(), bytes_of[r], ReduceDtype::Fp32, &e);
        });
    }
    for (auto& th : t) th.join();
    return ok;
}

void check_threads() {
    std::array<std::array<float, 3>, kWorld> d{};
    for (uint32_t r = 0; r < kWorld; ++r) d[r] = {float(r + 1u), 1.0e-8f * float(r + 1u), r == 0u ? 1.0f : 5.9604645e-08f};
    std::vector<const void*> parts;
    for (const auto& x : d) parts.push_back(x.data());
    std::array<float, 3> want{};
    banz::rank_order_sum(parts, want.data(), 3u, ReduceDtype::Fp32);
    banz::RankOrderReduce red(kWorld);
    const auto            ok    = run_ranks(red, d, {12u, 12u, 12u, 12u});
    bool                  equal = true;
    for (const auto& x : d) equal = equal && std::memcmp(x.data(), want.data(), 12u) == 0;
    check(ok[0] && ok[1] && ok[2] && ok[3] && equal, "4 rank threads leave with the rank order sum");
    const auto again = run_ranks(red, d, {12u, 12u, 12u, 12u});
    check(again[0] && again[3] && d[2][0] == 4.0f * want[0], "the next collective reuses the reduce");
    const auto bad = run_ranks(red, d, {12u, 12u, 12u, 8u});
    check(!bad[0] && !bad[1] && !bad[2] && !bad[3], "a rank with another size fails every rank");
}

void check_abort() {
    banz::RankOrderReduce    red(kWorld);
    std::array<float, 3>     v{};
    std::array<bool, 3>      ok{true, true, true};
    std::vector<std::thread> t;
    for (uint32_t r = 0; r < 3u; ++r) {
        t.emplace_back([&, r] { ok[r] = red.all_reduce(r, v.data(), 12u, ReduceDtype::Fp32, nullptr); });
    }
    red.abort();
    for (auto& th : t) th.join();
    check(!ok[0] && !ok[1] && !ok[2], "abort releases every waiting rank with a failure");
    check(!red.all_reduce(3u, v.data(), 12u, ReduceDtype::Fp32, nullptr), "a call after abort fails");
}

// One BF16 buffer of 8 values at arena offset 256, the X of collective record 0.
act::ActivationPlan one_buffer_plan() {
    act::ActivationPlan p;
    act::PlannedBuffer  b;
    b.name      = "L0.attn_out";
    b.dtype     = ge::kTpcDtBf16;
    b.row_elems = 8u;
    b.bytes     = 16u;
    b.offset    = 256u;
    p.buffers.push_back(b);
    act::RecordBinding rb;
    rb.routed = true;
    rb.params.push_back(act::ParamBinding{"X", act::Role::InOut, 0u, std::nullopt, 16u});
    p.records.push_back(rb);
    return p;
}

banz::dsv41::HostCopy fake_device(std::vector<uint8_t>& dev) {
    return [&dev](uint64_t va, void* host, uint64_t n, bool to_device, std::string* err) {
        const uint64_t off = va - kArenaVa;
        if (va < kArenaVa || off + n > dev.size()) {
            if (err != nullptr) *err = "outside the fake arena";
            return false;
        }
        if (to_device) std::memcpy(dev.data() + off, host, n);
        else std::memcpy(host, dev.data() + off, n);
        return true;
    };
}

void check_collective_cb() {
    const act::ActivationPlan            plan = one_buffer_plan();
    std::array<std::vector<uint8_t>, kWorld> dev;
    std::vector<const void*>             parts;
    for (uint32_t r = 0; r < kWorld; ++r) {
        dev[r].assign(512u, 0u);
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint16_t v = bf(0.37f * float(r + 1u) + 0.011f * float(i));
            std::memcpy(dev[r].data() + 256u + 2u * i, &v, 2u);
        }
        parts.push_back(dev[r].data() + 256u);
    }
    std::array<uint8_t, 16> want{};
    banz::rank_order_sum(parts, want.data(), 8u, ReduceDtype::Bf16);
    banz::OpDispatchRecord rec;
    rec.op_name = "mixer_allreduce";
    rec.op_kind = banz::StepOpKind::ALLREDUCE_SHM;
    banz::RankOrderReduce    red(kWorld);
    std::array<bool, kWorld> ok{};
    std::vector<std::thread> t;
    for (uint32_t r = 0; r < kWorld; ++r) {
        t.emplace_back([&, r] {
            ok[r] = banz::dsv41::rank_order_collective(plan, kArenaVa, r, red, fake_device(dev[r]))(rec, 0u, nullptr);
        });
    }
    for (auto& th : t) th.join();
    bool equal = true;
    for (const auto& d : dev) equal = equal && std::memcmp(d.data() + 256u, want.data(), 16u) == 0;
    check(ok[0] && ok[1] && ok[2] && ok[3] && equal, "the collective callback leaves every rank's X with the sum");
    rec.dispatch_idx = 7u;
    std::string err;
    check(!banz::dsv41::rank_order_collective(plan, kArenaVa, 0u, red, fake_device(dev[0]))(rec, 0u, &err) &&
              !red.all_reduce(1u, dev[1].data(), 16u, ReduceDtype::Bf16, nullptr),
          "a record without a planned X fails and aborts the reduce: " + err);
}

} // namespace

int main() {
    check_order();
    check_threads();
    check_abort();
    check_collective_cb();
    std::printf("test_rank_reduce: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
