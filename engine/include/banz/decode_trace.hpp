#pragma once

// Host intervals only. A completion wait can cover many overlapping device ops.
#ifdef BANZ_DECODE_TRACE
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>

namespace banz_trace {
#ifdef BANZ_DEVICE_TIMELINE
extern "C" void banz_device_snapshot(unsigned, unsigned, unsigned, long long);
extern "C" bool banz_device_probe_enabled(bool);
struct ProbeScope {
    bool previous;
    explicit ProbeScope(bool enabled) : previous(banz_device_probe_enabled(enabled)) {}
    ~ProbeScope() { banz_device_probe_enabled(previous); }
};
#endif
using Ns = long long;
inline Ns now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Event {
    Ns start, end;
    int layer, parent;
    unsigned long long a, b, c;
    char name[64];
};
struct State {
    const char* dir = std::getenv("BANZ_TRACE_DIR");
    unsigned calls[3][65]{};
    std::vector<Event> events;
    int layer = -1, parent = -1;
    unsigned dropped = 0;
    bool active = false;
};
inline thread_local State state;
// Keep startup prompts and cold runs from consuming the first sampled steps.
// Opt in per runner so other trace clients keep their existing sampling rules.
struct WarmWindow {
    inline static thread_local bool active = false;
    bool previous = active;
    WarmWindow() { active = true; }
    ~WarmWindow() { active = previous; }
    WarmWindow(const WarmWindow&) = delete;
    WarmWindow& operator=(const WarmWindow&) = delete;
    static bool enabled() {
        static const bool only_warm = [] {
            const char* value = std::getenv("BANZ_TRACE_WARM_ONLY");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        return !only_warm || active;
    }
};
struct Span {
    int index = -1;
    Span(const char* name, unsigned long long a=0, unsigned long long b=0, unsigned long long c=0) {
        auto& s = state;
        if (!s.active) return;
        if (s.events.size() >= 65536) { ++s.dropped; return; }
        index = static_cast<int>(s.events.size());
        auto& e = s.events.emplace_back();
        e.parent = s.parent;
        s.parent = index;
        e.layer = s.layer;
        e.a = a; e.b = b; e.c = c;
        std::snprintf(e.name, sizeof(e.name), "%s", name ? name : "unknown");
        for (char& ch : e.name) if (ch == ',' || ch == '\n' || ch == '\r') ch = '_';
        e.start = now();
    }
    void finish() {
        if (index < 0) return;
        auto& e = state.events[index];
        e.end = now();
        state.parent = e.parent;
        index = -1;
    }
    ~Span() { finish(); }
};
struct Layer {
    int previous;
    explicit Layer(int id) : previous(state.layer) { state.layer = id; }
    ~Layer() { state.layer = previous; }
};
struct Step {
    unsigned module = 8;
    unsigned mode, batch, rank, sample = 0;
    Ns tick = 1000000000, start = 0;
    Step(unsigned m, unsigned b, unsigned r, bool enabled) : mode(m), batch(b), rank(r) {
        auto& s = state;
        if (!enabled || !s.dir || !*s.dir || s.active || b > 64 || m >= 3) return;
        const unsigned n = ++s.calls[m][b];
        if (n != 5 && n != 8) return;
        sample = n;
        s.events.clear();
        s.events.reserve(65536);
        s.dropped = 0;
        Ns prev = now();
        for (int i=0; i<512; ++i) {
            Ns t = now();
            if (t > prev && t-prev < tick) tick = t-prev;
            prev = t;
        }
        s.active = true;
        start = now();
    }
    ~Step() {
        if (!sample) return;
        const auto end = now();
        auto& s = state;
        s.active = false;
#ifdef BANZ_DEVICE_TIMELINE
        if (mode && module < 8) banz_device_snapshot(module, batch, sample, end);
#endif
        char path[4096];
        int len = std::snprintf(path, sizeof(path), "%s/%s_b%u_r%u_s%u_%d.csv", s.dir,
            mode==2 ? "glm" : mode==1 ? "async" : "sync", batch, rank, sample, int(getpid()));
        FILE* f = len>0 && size_t(len)<sizeof(path) ? std::fopen(path,"wx") : nullptr;
        if (!f) { std::perror("decode trace open"); return; }
        std::fprintf(f,"id,parent,layer,name,start_ns,end_ns,a,b,c\n");
        std::fprintf(f,"-1,-2,-1,step,%lld,%lld,%lld,%u,%zu\n",start,end,tick,s.dropped,s.events.size());
        size_t id = 0;
        for (const auto& e : s.events)
            std::fprintf(f,"%zu,%d,%d,%s,%lld,%lld,%llu,%llu,%llu\n",id++,e.parent,e.layer,
                         e.name,e.start,e.end,e.a,e.b,e.c);
        if (std::fclose(f)) std::perror("decode trace close");
    }
};
}
#define BANZ_TRACE_STEP(...) ::banz_trace::Step trace_step(__VA_ARGS__)
#define BANZ_TRACE_SPAN(...) ::banz_trace::Span trace_span(__VA_ARGS__)
#define BANZ_TRACE_LAYER(i) ::banz_trace::Layer trace_layer(i)
#define BANZ_TRACE_PHASE(name) ::banz_trace::Span trace_phase(name)
#define BANZ_TRACE_END() trace_phase.finish()
#else
#define BANZ_TRACE_STEP(...) ((void)0)
#define BANZ_TRACE_SPAN(...) ((void)0)
#define BANZ_TRACE_LAYER(i) ((void)0)
#define BANZ_TRACE_PHASE(name) ((void)0)
#define BANZ_TRACE_END() ((void)0)
#endif
