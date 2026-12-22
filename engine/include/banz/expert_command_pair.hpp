// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <thread>
#include <utility>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ge {
// Single producer. Construct once per active decode lane. Each builder owns
// its descriptor cache, error buffer and preallocated command storage.
// Only the caller may upload to the card. Never submit if prepare fails.
class ExpertCommandPair {
    class Worker {
        enum State : unsigned { idle, run, stop };
        alignas(64) std::atomic<unsigned> state{idle};
        std::function<bool()> job;
        std::exception_ptr failure;
        bool ok=false;
        std::thread thread;

        static void relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        void loop() {
            using Clock=std::chrono::steady_clock;
            for(;;){
                const auto until=Clock::now()+std::chrono::milliseconds(20);
                while(state.load(std::memory_order_acquire)==idle){
                    for(unsigned i=0;i<256 && state.load(std::memory_order_relaxed)==idle;++i)
                        relax();
                    if(Clock::now()>=until)state.wait(idle,std::memory_order_acquire);
                }
                if(state.load(std::memory_order_acquire)==stop)return;
                try { ok=job(); }
                catch(const std::exception&) { failure=std::current_exception(); ok=false; }
                state.store(idle,std::memory_order_release);
            }
        }
    public:
        template<class Init>
        Worker(Init init,unsigned index):thread([this,init,index]{init(index);loop();}){}
        ~Worker(){
            state.store(stop,std::memory_order_release);
            state.notify_one();
            thread.join();
        }
        template<class F>
        void bind(F& f){ job=std::ref(f); failure=nullptr; }
        void start(){
            state.store(run,std::memory_order_release);
            state.notify_one();
        }
        bool finish(){
            while(state.load(std::memory_order_acquire)!=idle)relax();
            job=nullptr;
            return ok;
        }
        void check() const { if(failure)std::rethrow_exception(failure); }
    };
    Worker gate,down;
public:
    ExpertCommandPair():ExpertCommandPair([](unsigned) noexcept {}){}
    // Optional nonthrowing per-thread setup, for instance NUMA affinity.
    template<class Init>
    explicit ExpertCommandPair(Init init):gate(init,0),down(init,1){
        static_assert(noexcept(init(0u)));
    }
    template<class Gate,class Down,class Upload>
    bool prepare(Gate&& g,Down&& d,Upload&& upload){
        gate.bind(g);
        down.bind(d);
        down.start();
        gate.start();
        struct FinishGuard {
            Worker& gate;
            Worker& down;
            bool    finished = false;
            ~FinishGuard() {
                if (!finished) {
                    gate.finish();
                    down.finish();
                }
            }
        } guard{gate, down, false};
        const bool published = upload();
        guard.finished = true;
        const bool a=gate.finish();
        const bool b=down.finish();
        gate.check();
        down.check();
        return a && b && published;
    }
};
} // namespace ge
