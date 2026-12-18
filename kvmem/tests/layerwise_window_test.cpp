#include "kvmem/layerwise_window.hpp"
#include "layerwise_window_upstream_prefix.hpp"
#include "kvmem/kvmem_store.hpp"
#include "kvmem/layerwise_pressure.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool value,const char * message) { if (!value) throw std::runtime_error(message); }
template<class F> int64_t result(F function) {
    try { return int64_t(function()); }
    catch (const kvmem::MemoryError & e) { return e.code()==kvmem::MemoryErrorCode::BudgetExceeded ? -2:-1; }
}
void pin_budgets() {
    using Pages=std::vector<uint64_t>;
    using Domain=kvmem::LayerwisePinDomain;
    using Spans=std::vector<std::pair<int64_t,int64_t>>;
    kvmem::LayerwiseRequestEnvelope env;
    env.prompt_end=131072;
    const uint32_t expected32[]={384,1216,2848,6144,12672};
    const uint32_t expected64[]={384,1216,2816,6144,12672};
    for (uint32_t block:{32u,64u}) {
        env.block_tokens=block;
        for (unsigned i=0;i<5;++i) {
            const auto budget=4096u<<i;
            const auto expected=(block==32 ? expected32:expected64)[i];
            kvmem::KvMemStoreConfig cfg;
            cfg.block_tokens=block; cfg.select_budget=budget;
            cfg.sink_blocks=cfg.recent_blocks=1024/block;
            kvmem::KvMemStore policy(cfg);
            policy.register_append(uint32_t(env.prompt_end));
            const auto base=policy.query_fixed_blocks({});
            Domain query;
            query.required.insert(base.begin(),base.end());
            for (uint32_t reserve:{2048u,4096u}) {
                env.generation_tokens=reserve;
                kvmem::LayerwiseWindowPlan plan(env,budget+reserve);
                const auto pins=plan.working_set_pages({{1024,1024+expected},{24576,24577}},env.prompt_end,{query});
                const auto& u=pins.layers.front();
                require(u.dynamic*block==budget-2048 && u.ratio_limit*block==expected &&
                        u.added*block==expected && pins.admitted==1,"wrong history budget or block rounding");
                std::vector<uint32_t> ids(pins.pages.begin(),pins.pages.end());
                const auto fixed=policy.query_fixed_blocks(ids);
                require(std::includes(fixed.begin(),fixed.end(),base.begin(),base.end()),"Query displaced protected pages");
                if (reserve==2048)
                    std::cout<<"history="<<budget<<" block="<<block<<" dynamic="<<u.dynamic*block
                             <<" limit="<<u.limit*block<<"\n";
                plan.pin_cap_tokens=8192;
                const auto capped=plan.working_set_pages({},env.prompt_end,{query}).layers.front();
                require(capped.limit*block==std::min(8192u,expected) && !capped.added,"explicit legacy cap");
            }
        }
    }

    env.block_tokens=32; env.generation_tokens=128; env.prompt_end=512;
    kvmem::LayerwiseWindowPlan plan(env,128+8*32);
    kvmem::MemorySnapshot memory;
    for (uint64_t id=0;id<16;++id) memory.blocks.push_back({{{42,3},id,id*32,32,1,1},1});
    Pages a{0,1,2,3,4,5,6,7,8,10,15}, b{0,1,2,4,5,6,7,8,9,10,14,15};
    const auto pressure=[&](const Pages& resident,const Pages& mandatory) {
        memory.resident=resident;
        return Domain{kvmem::layerwise_pressure_domain(memory,mandatory,8,1,2).fixed,&resident};
    };
    // Page 10 is in the resident tail on A only. Pages 0 and 15 are
    // already protected on both layers.
    const auto left=pressure(a,{0,10,15}),right=pressure(b,{0,10,15});
    require(left.required==std::set<uint64_t>{0,10,15} &&
            right.required==std::set<uint64_t>{0,10,14,15},"resident Recent and question union");
    const auto tight=plan.working_set_pages({{32,64}},512,{left,right});
    require(tight.layers[0].limit==1 && tight.layers[1].limit==0 && tight.pages.empty(),
            "must fit every layer");
    plan.pin_ratio_ppm=500000;
    const auto partial=plan.working_set_pages({{64,128}},512,{left,right});
    require(partial.pages.empty() && partial.layers[1].limit==2,"partly evicted file restored on Pressure");
    const auto resident_a=pressure(a,{15}),resident_b=pressure(b,{15});
    const auto split=plan.working_set_pages({{320,352},{32,64}},512,{resident_a,resident_b});
    require(split.pages==Pages{1,10} && split.layers[0].added==1 && split.layers[0].overlap==1 &&
            split.layers[1].added==2 && !split.layers[1].overlap,"different resident tails charged identically");
    const auto after=pressure(b,{15,1,10});
    require(std::includes(after.required.begin(),after.required.end(),
                          resident_b.required.begin(),resident_b.required.end()),"Pressure displaced Recent");
    const Spans ranked{{320,352},{0,40},{40,61},{64,128},{128,160},{160,192}};
    const auto shared=plan.working_set_pages(ranked,512,{left,right});
    require(shared.pages==Pages{0,1,4,10} && shared.admitted==4 && shared.layers[0].added==2 &&
            shared.layers[1].overlap==2,"rank, missing middle page, physical overlap or skip-and-continue");
    const auto query=plan.working_set_pages({{64,128}},512,{{left.required}});
    require(query.pages==Pages{2,3},"fresh Query can recall a whole file");
    const auto overlap=plan.working_set_pages({{0,33},{33,64}},512,{left,right});
    require(overlap.admitted==2 && overlap.layers[0].added==1 && overlap.layers[0].overlap==1 &&
            overlap.layers[0].dynamic-overlap.layers[0].added==4,"unused quota must stay dynamic");
    plan.pin_cap_tokens=63;
    require(plan.working_set_pages({{32,96},{128,160}},512,{left,right}).pages==Pages{4},
            "absolute cap must floor to a block and skip entire span");
    plan.pin_cap_tokens.reset();
    require(plan.working_set_pages({{32,512},{0,16}},512,{left}).pages==Pages{0},"oversize span");
    require(plan.working_set_pages({},512,{left}).pages.empty(),"stale pins survived expiry");
    require(plan.working_set_pages({{32,128}},64,{{{0},&a}}).pages==Pages{1},"pending prefill");
    require(plan.working_set_pages({{32,160}},64,{{{0},&a}}).pages.empty(),"partial oversized prefill");
    require(plan.working_set_pages({{288,320}},512,{{{0,1,2,3,4,5,6,7}}}).pages.empty(),"no free pages");
    plan.pin_ratio_ppm=0;
    require(plan.working_set_pages({{32,64}},512,{left}).pages.empty(),"zero ratio");
    require(result([&]{return plan.working_set_pages({{1,33},{31,64}},512,{left}).pages.size();})==-1,
            "overlapping pin spans");
    require(result([&]{return plan.working_set_pages({{32,513}},512,{left}).pages.size();})==-1,
            "pin outside prompt");
}
void final_window_reservation() {
    using Action=kvmem::LayerwiseWindowAction;
    for (uint64_t b:{32u,64u}) {
        kvmem::LayerwiseRequestEnvelope e;
        e.block_tokens=uint32_t(b); e.generation_tokens=4*b; e.rolling_active_window=true;
        const auto start=12*b, rows=b+23;
        e.prompt_end=start+rows;
        e.query=kvmem::QueryRange{start+19,e.prompt_end-7};
        e.replay=kvmem::QueryRange{start+15,e.prompt_end};
        const kvmem::LayerwiseWindowPlan original(e,8*b);
        e.reserve_query_final_window=true;
        const kvmem::LayerwiseWindowPlan plan(e,8*b);
        require(plan.query_evaluation()->begin==start && plan.query_evaluation()->end==e.prompt_end,
                "alignment or template trailer lost");
        require(original.admit({0,0},8*b)==5*b && plan.admit({0,0},8*b)==6*b,
                "early prefill lost ordinary capacity");
        require(plan.prefill_boundary(0)==int64_t(5*b),"import must reserve without a live offset");
        require(result([&]{return plan.prefill_boundary(3*b,3*b+1);})==-1,"invalid offset");
        require(plan.action({5*b,5*b})==Action::None && plan.action({6*b,6*b})==Action::Pressure,
                "ordinary Pressure threshold");
        // Same resident extent, different amounts of compressed history.
        require(plan.admit({9*b,4*b},3*b)==2*b && plan.admit({10*b,4*b},3*b)==b,
                "equality must reserve the whole projection");
        require(plan.action({10*b,5*b})==Action::None && plan.action({11*b,5*b})==Action::Pressure,
                "dispatch and admission disagree about reach");
        require(plan.admit({11*b-1,5*b-1},b)==1 && plan.admit({11*b,4*b},2*b)==b,
                "unaligned prefix or post-Pressure admission crossed Query");
        require(plan.action({start,5*b})==Action::Query && !plan.admit({start,5*b},rows-1) &&
                plan.admit({start,5*b},rows+1)==rows,"atomic projection split");
        e.probe_tokens=b; e.pressure_probe_tokens=b;
        const kvmem::LayerwiseWindowPlan probe(e,8*b);
        require(probe.admit({0,0},8*b)==5*b && probe.prefill_boundary(11*b,7*b)==int64_t(4*b),
                "probe margins lost");
        e.query.reset(); e.replay.reset();
        require(kvmem::LayerwiseWindowPlan(e,8*b).admit({0,0},8*b)==5*b,"append-only window changed");
        e.probe_tokens=e.pressure_probe_tokens=0;
        e.prompt_end=8192;
        e.generation_tokens=1024;
        e.query=kvmem::QueryRange{7680,8185};
        e.replay=kvmem::QueryRange{7680,8192};
        // Mirror the adapter: after Pressure the next tile uses B resident
        // tokens, and the atomic Query selects B history tokens.
        const auto count=[&](bool defer) {
            e.reserve_query_final_window=defer;
            const kvmem::LayerwiseWindowPlan window(e,5120);
            kvmem::LayerwiseWindowState state{};
            unsigned pressures=0;
            while (state.history<7680) {
                if (window.action(state)==Action::Pressure) {
                    ++pressures;
                    state.visible_tokens=4096;
                }
                const auto n=window.admit(state,512);
                require(n && n%b==0 && state.history+n<=7680 && state.visible_tokens+n<=5120-2*b,
                        "invalid prefill tile");
                state.history+=n;
                state.visible_tokens+=n;
            }
            require(window.action(state)==Action::Query && state.visible_tokens+512+b<=5120 &&
                    window.admit(state,512)==512,"Query lacks native headroom");
            return pressures;
        };
        require(count(false)==7 && count(true)==4,"unexpected prefill Pressure count");
    }
}
void fixtures(const char * path) {
    std::ifstream file(path); require(bool(file),"missing independently generated pinned RequestPlan fixtures");
    std::string line; size_t cases=0;
    while (std::getline(file,line)) {
        if (line.empty() || line[0]=='#') continue;
        std::istringstream row(line); std::vector<int64_t> v; int64_t value;
        while (row>>value) v.push_back(value);
        require(v.size()==25,"invalid RequestPlan fixture shape");
        kvmem::LayerwiseRequestEnvelope e;
        e.block_tokens=uint32_t(v[1]); e.prompt_end=uint64_t(v[2]); e.generation_tokens=uint64_t(v[3]);
        e.output_tokens=uint64_t(v[4]); e.rolling_active_window=v[5]!=0;
        e.prefill_window=kvmem::LayerwiseWindowPolicy(v[6]); e.reserve_query_output=v[7]!=0;
        e.probe_tokens=uint64_t(v[8]); e.pressure_probe_tokens=uint64_t(v[9]); e.has_query_mandatory=v[10]!=0;
        if (v[11]>=0) e.query=kvmem::QueryRange{uint64_t(v[11]),uint64_t(v[12])};
        if (v[13]>=0) e.replay=kvmem::QueryRange{uint64_t(v[13]),uint64_t(v[14])};
        kvmem::LayerwiseWindowPlan plan(e,uint64_t(v[15]));
        const kvmem::LayerwiseWindowState state{uint64_t(v[16]),uint64_t(v[17])};
        const int64_t actual[]{result([&]{return int(plan.action(state));}),
            result([&]{return plan.admit(state,uint64_t(v[18]));}),
            result([&]{return plan.selection_budget(state.history);}),
            plan.prefill_checkpoint() ? int64_t(*plan.prefill_checkpoint()):-1,
            int64_t(plan.generation_checkpoint()),plan.prefill_boundary(state.history)};
        for (size_t i=0;i<6;++i) if (actual[i]!=v[19+i])
            throw std::runtime_error("pinned RequestPlan fixture "+std::to_string(v[0])+" field "+std::to_string(i)+
                " actual="+std::to_string(actual[i])+" expected="+std::to_string(v[19+i]));
        ++cases;
    }
    require(cases>=1000,"insufficient independent ordinary request fixtures");
    std::cout<<"pinned RequestPlan AST fixtures passed: "<<cases<<'\n';
}
}

int main(int argc,char ** argv) {
    try {
        pin_budgets();
        final_window_reservation();
        if (argc==2 && std::string(argv[1])=="--native-reference-stream") {
            unsigned kind;uint64_t a,b,c;
            while(std::cin>>kind>>a>>b>>c)
                std::cout<<(kind==0 ? qw3::detail::kvmem_branch_safe_prompt_checkpoint_split(a,b,uint32_t(c)) :
                    qw3::detail::kvmem_replay_capture_begin(a,b,c))<<'\n';
            return 0;
        }
        if (argc==5 && std::string(argv[1])=="--native-reference") {
            const auto prompt=std::stoull(argv[2]),base=std::stoull(argv[3]);
            const auto block=uint32_t(std::stoul(argv[4]));
            std::cout<<qw3::detail::kvmem_branch_safe_prompt_checkpoint_split(prompt,base,block)<<'\n'; return 0;
        }
        if (argc==5 && std::string(argv[1])=="--native-replay") {
            std::cout<<qw3::detail::kvmem_replay_capture_begin(std::stoull(argv[2]),std::stoull(argv[3]),std::stoull(argv[4]))<<'\n';
            return 0;
        }
        kvmem::LayerwiseRequestEnvelope e; e.prompt_end=512; e.block_tokens=32; e.generation_tokens=128;
        kvmem::LayerwiseWindowPlan plan(e,256);
        require(plan.action({192,192})==kvmem::LayerwiseWindowAction::Pressure,"prefill did not visit C-2b");
        require(plan.action({191,191})==kvmem::LayerwiseWindowAction::None,"unaligned accepted tail selected early");
        require(plan.admit({191,191},64)==1,"admission did not seal the accepted partial tail at boundary");
        e.prefill_window=kvmem::LayerwiseWindowPolicy::KeepSelected;
        require(kvmem::LayerwiseWindowPlan(e,256).action({224,224})==kvmem::LayerwiseWindowAction::Exhausted,
                "keep-selected silently became rolling Pressure");
        e.rolling_active_window=true;
        require(kvmem::LayerwiseWindowPlan(e,256).action({512,224})==kvmem::LayerwiseWindowAction::Pressure,
                "rolling output did not use C-b");
        e.prefill_window=kvmem::LayerwiseWindowPolicy::Pressure; e.query=kvmem::QueryRange{403,431};
        e.replay=kvmem::QueryRange{399,439};
        kvmem::LayerwiseWindowPlan query(e,256);
        require(query.query_evaluation()->begin==384 && query.query_evaluation()->end==439,"Query/header origin was shortened");
        require(query.admit({384,64},54)==0 && query.admit({384,64},55)==55,"atomic Query was split");
        require(result([&]{return query.admit({385,65},64);})==-1,"accepted origin inside complete Query was allowed");
        require(result([&]{return query.admit({384,224},55);})==-2,"atomic Query bypassed native capacity proof");
        require(result([&]{return plan.admit({100,101},32);})==-1,"foreign physical extent was accepted");
        require(result([&]{return plan.admit({UINT64_MAX,0},32);})==-1,"native coordinate overflow was accepted");
#ifdef KVMEM_WINDOW_FIXTURE_PATH
        fixtures(argc==2 ? argv[1]:KVMEM_WINDOW_FIXTURE_PATH);
#else
        require(argc==2,"provide pinned AST fixture file"); fixtures(argv[1]);
#endif
        return 0;
    } catch (const std::exception & e) { std::cerr<<e.what()<<'\n'; return 1; }
}
