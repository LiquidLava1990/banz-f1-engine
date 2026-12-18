#include "banz_hbm_window.hpp"
#include <cmath>
#include <iostream>
#include <limits>
using namespace banz::hbm;
#define CHECK(x) do { if (!(x)) { std::cerr << "failed " << __LINE__ << '\n'; return 1; } } while (0)
int main() {
    Window w;
    auto load=[&](const std::string& s){std::istringstream input(s);return load_window(input,w);};
    const std::string header="4 100 1000100\n";
    const std::string data=" 990100 2 2 100 1 19600001 1 2450001 980000000\n";
    const auto first=header+"0"+data;
    CHECK(load(first+"1"+data+"3"+data+"2"+data));
    CHECK(w.read_pct()==80 && w.bus_pct()==90 && w.reads/w.useful==2 && w.slowest_ms==0.99);
    CHECK(w.useful_pct()==40 && w.traffic_floor_ms()==0.9 && w.traffic_floor_ms()>w.read_target_ms());
    // Synthetic TP8, 32 rows of 49 MB useful per rank. Only the last rank
    // has enough additional traffic to rule out 70% in the common window.
    std::string tp8 = "8 0 1000000\n";
    for (int i=0;i<8;++i) {
        tp8 += std::to_string(i)+" 1000000 1 1 1 0 1568000000 0 "+
            (i==7 ? "800000000" : "200000000")+" 1568000000\n";
    }
    CHECK(load(tp8) && w.useful_pct()==64 && w.ranks.size()==8);
    CHECK(w.useful_target_ms(0.70)>w.useful_target_ms(0.90));
    CHECK(w.useful_excess_bytes(w.ranks[0],0.70)==0);
    CHECK(w.useful_excess_bytes(w.ranks[7],0.70)==128000000);
    CHECK(w.useful_excess_bytes(w.ranks[0],0.90)>0);
    CHECK(!load(tp8.substr(0,tp8.find("7 1000000"))));
    CHECK(load("2 0 1000000\n0 990000 1 1 1 0 2450000000 0 0 2450000000\n"
               "1 940000 1 1 1 0 1470000000 0 0 1470000000"));
    CHECK(w.read_pct()==80 && w.traffic_floor_ms()==1 && w.traffic_floor_ms()>w.read_target_ms());
    CHECK(w.read_ceiling_pct()==80 && w.excess_bytes(w.ranks[1])==0);
    CHECK(std::ceil(w.excess_bytes(w.ranks[0]))==272222223);
    CHECK(load("1 0 1000000\n0 1000000 1 1 1 0 2205000000 0 245000000 100"));
    CHECK(w.read_ceiling_pct()==90 && w.excess_bytes(w.ranks[0])==0);
    CHECK(load("1 0 1000000\n0 1000000 1 1 1 0 0 0 0 100"));
    CHECK(w.read_ceiling_pct()==0);
    CHECK(!load(first) && w.ranks.empty());
    CHECK(!load(first+"0"+data+"1"+data+"2"+data+"3"+data));
    CHECK(!load(header+"4"+data));
    CHECK(!load("1 0 0\n0"+data));
    CHECK(!load("1 0 1000000\n0 900000 0 1 1 0 10 0 20 100"));
    CHECK(!load("1 0 1000000\n0 900000 0 0 1 20 10 0 20 100"));
    CHECK(!load("1 0 1000000\n0 900000 0 0 1 1 2 20 0 100"));
    CHECK(!load("1 0 1000000\n0 900000 0 0 0 0 10 0 20 100"));
    CHECK(!load("1 0 1000000\n0 900000 0 0 1 0 2450000000 0 1 100"));
    CHECK(!load("1 0 1000000\n0 900000 0 0 1 0 1 0 1 -1"));
    CHECK(load("1 0 1000000\n0 900000 0 0 1 0 2205000000 0 1 100") && w.read_pct()==90);
    CHECK(w.read_target_ms()==1 && w.traffic_floor_ms()<1);
    auto proxy=benchmark_fields("eff_bw_gbs",30.8,1,4,15.6584);
    CHECK(proxy.find("\"proxy_cluster_pct\":20.07")!=std::string::npos);
    CHECK(proxy.find("\"hbm_read_pct\":null")!=std::string::npos);
    for (auto s : {benchmark_fields("rate",30.8,16,4,15),benchmark_fields("rate",5.729,1,1,0),
                  benchmark_fields("rate",5.729,1,1,std::numeric_limits<double>::infinity())})
        CHECK(s.find("\"rate\":null")!=std::string::npos);
    std::cout << "{" << proxy << "}\n";
}
