// SPDX-License-Identifier: Apache-2.0
#pragma once
// Diagnostic only. Requires API mode and HBM payload event 13. A transaction
// count is not a byte count. Keep all profiling outside ordinary timing runs.
#include <habanalabs/hlthunk.h>
#include <habanalabs/synapse_common_types.h>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>
namespace ge {
struct HbmReadTrace {
    std::map<uint32_t,uint64_t> per_controller;
    uint64_t entries=0, reads=0;
    template<class Submit>
    bool capture(int fd,Submit&& submit) {
        entries=reads=0;
        per_controller.clear();
        if(fd<0 || hlthunk_profiler_start(fd))return false;
        struct StopGuard {
            int  fd;
            bool armed = true;
            ~StopGuard() {
                if (armed) hlthunk_profiler_stop(fd);
            }
        } stop_guard{fd, true};
        const bool ok = submit();
        stop_guard.armed = false;
        if(hlthunk_profiler_stop(fd) || !ok)return false;
        uint64_t bytes=0;
        if(hlthunk_profiler_get_trace(fd,nullptr,&bytes,&entries) ||
           !bytes || bytes>128u*1024*1024 || entries>bytes/sizeof(synTraceEvent))return false;
        std::vector<uint8_t> data(bytes);
        if(hlthunk_profiler_get_trace(fd,data.data(),&bytes,&entries) ||
           bytes>data.size() || entries>bytes/sizeof(synTraceEvent))return false;
        for(uint64_t i=0;i<entries;++i){
            synTraceEvent e;
            std::memcpy(&e,data.data()+i*sizeof(e),sizeof(e));
            if(e.name && std::strcmp(e.name,"SCH_IN_RD_TRANS")==0){
                ++per_controller[e.engineIndex];
                ++reads;
            }
        }
        return true;
    }
};
} // namespace ge
