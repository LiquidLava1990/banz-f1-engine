// SPDX-License-Identifier: Apache-2.0
#include "banz/expert_command_pair.hpp"
#include <cstdio>
#include <cstdlib>

int main(){
    ge::ExpertCommandPair pair;
    const auto main_id=std::this_thread::get_id();
    unsigned ga=0,da=0,pub=0;
    for(unsigned i=1;i<=10000;++i){
        if(i==5000)std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const auto fail=i%7;
        auto action=[&](unsigned& counter,unsigned stage){
            if((std::this_thread::get_id()==main_id)!=(stage==3))std::abort();
            counter=i;
            if(fail==stage+3)throw stage;
            return fail!=stage;
        };
        try{
            bool ok=pair.prepare([&]{return action(ga,1);},[&]{return action(da,2);},
                                 [&]{return action(pub,3);});
            if(fail>3 || ok!=(fail==0))return 1;
        }catch(unsigned stage){
            if(stage+3!=fail)return 2;
        }
        if(ga!=i || da!=i || pub!=i)return 3;
    }
    std::puts("PASS 10000 builds, all failure and exception paths joined, idle wake and caller upload");
}
