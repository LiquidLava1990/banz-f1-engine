#pragma once

// Diagnostic build only. Keep every layer's router IDs live until step completion.
#ifdef BANZ_ROUTE_CAPTURE
#ifdef BANZ_ROUTE_REPLAY_EXPORT
#include <string>
#endif
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
namespace banz::routes {
constexpr unsigned max_rows = 64;
constexpr uint64_t stride = max_rows * 8 * sizeof(int32_t);
struct Address {
    uint64_t& slot;
    uint64_t old;
    Address(uint64_t& ref, uint64_t replacement) : slot(ref), old(ref) { slot = replacement; }
    ~Address() { slot = old; }
};
template<class Read> struct Capture {
    uint64_t base;
    unsigned rows, layers, experts, rank;
    Read read;
    ~Capture() {
        if (!rows || rows > max_rows) return;
        static thread_local unsigned calls[max_rows+1]{};
        const unsigned step = ++calls[rows];
        // Include three warmups before a 64-step decode benchmark.
        if (step > 3 + 64) return;
        std::vector<int32_t> ids(layers*stride/sizeof(int32_t));
        if (!read(ids.data(),base,layers*stride)) {
            std::fprintf(stderr,"ROUTE_ERROR,read,%u,%u,%u\n",rank,rows,step);
            return;
        }
        unsigned total = 0, pairs = 0;
        // Count weight passes for each possible maximum group size. A new
        // pass starts at route 1, width+1, ... within one expert and layer.
        unsigned groups3 = 0, groups4 = 0, groups8 = 0, groups16 = 0;
        uint64_t hash = 14695981039346656037ULL;
        for (unsigned l=0; l<layers; ++l) {
            std::vector<unsigned> count(experts), last(experts);
            for (unsigned i=0; i<rows*8; ++i) {
                const unsigned id = ids[l*stride/sizeof(int32_t)+i];
                if (id>=experts || last[id]==1+i/8) {
                    std::fprintf(stderr,"ROUTE_ERROR,id,%u,%u,%u,%u,%u,%u\n",rank,rows,step,l,i,id);
                    return;
                }
                last[id]=1+i/8;
                hash=(hash^id)*1099511628211ULL;
                total += ++count[id]==1;
                pairs += count[id]%2==0;
                groups3 += (count[id]-1)%3==0;
                groups4 += (count[id]-1)%4==0;
                groups8 += (count[id]-1)%8==0;
                groups16 += (count[id]-1)%16==0;
            }
#ifdef BANZ_ROUTE_REPLAY_EXPORT
            // Preserve token and top-k order for offline expert scheduling.
            // A single write keeps the layer intact when ranks share stderr.
#ifdef BANZ_ROUTE_EXPORT_ALL_STEPS
            if (!rank) {
#else
            if (!rank && (step == 4 || step == 33 || step == 64)) {
#endif
                std::string row_ids;
                for (unsigned i=0; i<rows*8; ++i) {
                    row_ids += ',';
                    row_ids += std::to_string(ids[l*stride/sizeof(int32_t)+i]);
                }
                std::fprintf(stderr,"ROUTE_IDS,%u,%u,%u%s\n",rows,step,l,row_ids.c_str());
            }
#endif
        }
        std::fprintf(stderr,"ROUTE_SAMPLE,%u,%u,%u,%u,%u,%u,%llu\n",
                     rank,rows,step,layers,total,pairs,(unsigned long long)hash);
        std::fprintf(stderr,"ROUTE_GROUPS,%u,%u,%u,%u,%u,%u,%u,%llu\n",
                     rank,rows,step,groups3,groups4,groups8,groups16,(unsigned long long)hash);
    }
};
}
#endif
