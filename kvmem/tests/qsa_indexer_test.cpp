#include "memory_test_support.hpp"
#include "kvmem/qsa_indexer.hpp"
#include "kvmem/query_quota.hpp"
#include "kvmem/kvmem_store.hpp"
#include "kvmem/layerwise_pressure.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>

static void close(double a,double b) { CHECK(std::abs(a-b)<1e-12); }

static void quota_test() {
    // The first two picks overlap. Both channels must refill simultaneously.
    const std::vector<double> a{99,8,7,6,5,4,3,2,1,99};
    const std::vector<double> b{99,8,7,1,2,3,4,5,6,99};
    const std::vector<uint32_t> fixed{0,9,9};
    auto pick=[&](unsigned percent) { return kvmem::query_page_quota(a,b,fixed,6,percent); };
    CHECK(pick(0)==std::vector<double>({0,1,1,1,1,0,0,0,0,0}));
    CHECK(pick(50)==std::vector<double>({0,1,1,1,0,0,0,0,1,0}));
    CHECK(pick(100)==std::vector<double>({0,1,1,0,0,0,0,1,1,0}));
    for (unsigned pct=0;pct<=100;++pct) for (unsigned budget=2;budget<=10;++budget) {
        auto z=kvmem::query_page_quota(a,b,fixed,budget,pct);
        CHECK(z==kvmem::query_page_quota(b,a,fixed,budget,100-pct));
        CHECK(!z[0] && !z[9] && std::accumulate(z.begin(),z.end(),0.)==budget-2);
        CHECK(kvmem::query_page_quota(a,a,fixed,budget,pct)==
              kvmem::query_page_quota(a,b,fixed,budget,0));
    }
    bool rejected=false;
    try { (void)pick(101); } catch (const std::invalid_argument&) { rejected=true; }
    CHECK(rejected);

    // Fixed page 0 gets no slot. Strong repeated votes for 1 and 2 compete
    // with one very strong vote for 3 across two append calls.
    kvmem::IndexerConfig cfg{1,4,1};
    cfg.vote=kvmem::IndexerVote::Raw;
    const float logits[]={0,5,4,0,0,0,0, 0,5,4,0,0,0,0, 0,0,0,7,0,0,0};
    for (unsigned pct : {0u,50u,100u}) {
        cfg.query_peak_percent=pct;
        kvmem::IndexerScoring s(cfg,4,4);
        s.append(4,2,7,logits);
        s.append(6,1,7,logits+14);
        auto z=s.scores().query_ordinals({0},3);
        if (!pct) CHECK(z[1]>z[2] && z[2]>z[3]);
        if (pct==50) CHECK(z==std::vector<double>({0,1,0,1}));
        if (pct==100) CHECK(z[3]>z[1] && z[1]>z[2]);
    }
}

static void score_test() {
    // At position 8 only groups 0 and 1 are visible. At 11, the public
    // suffix completes group 2 and contributes to both denominators.
    const float rows[][3]={{0,0,100},{0,0,100},{0,0,100},{3,2,5}};
    IndexerScoring s({4,2,4},10,8);
    s.append(8,3,3,rows[0]);
    s.append(11,1,3,rows[3]);
    const auto& x=s.scores();
    close(x.primary[0],1.5+3./8.);
    close(x.primary[1],1.5);
    close(x.primary[2],.5*5./8.);
    close(x.secondary[0],.3);
    close(x.secondary[1],.2);
    close(x.secondary[2],.25);
    CHECK(x.ordinals()==std::vector<double>({3,2,1}));
    IndexerScoring ties({4,1,4},12,11);
    const float logits[]={2,2,0,5};
    ties.append(11,1,3,logits);
    CHECK(ties.scores().primary==std::vector<double>({1,0,0}));
    IndexerScoring suffix({4,1,4},12,15);
    suffix.append(15,1,4,logits);
    CHECK(suffix.scores().primary==std::vector<double>({0,0,0}));
    CHECK(suffix.scores().ordinals()==std::vector<double>({3,2,1}));
    bool caught=false;
    try { s.append(13,1,3,logits); } catch (const std::invalid_argument&) { caught=true; }
    CHECK(caught);
    caught=false;
    const float bad[]={std::numeric_limits<float>::quiet_NaN(),1,1};
    try { s.append(12,1,3,bad); } catch (const std::invalid_argument&) { caught=true; }
    CHECK(caught);
}

static void pressure_test() {
    LayerwisePrefillOptions cfg{4,8,8,4,2,8.,LayerwisePrefillScorer::IndexerRaw};
    auto competitive=cfg;
    competitive.competitive_tokens=12;
    LayerwisePrefillPressure gated({42,3},{2},competitive);
    CHECK(gated.rows(0,8,0).empty());
    CHECK(gated.rows(8,4,8)==std::vector<uint32_t>({3}));
    CHECK(gated.rows(12,4,0).empty()); // compacted local view
    CHECK(gated.rows(8,4,8,true).empty());
    LayerwisePrefillPressure pressure({42,3},{2},cfg);
    LayerwisePrefillAcceptance p{{true,{42,3},1,1,4,1},4,4,0,{1,3},{{2,{0},{0},{3.,5.}}}};
    CHECK(pressure.accept(p));
    CHECK(!pressure.accept(p));
    p.history={true,{42,3},2,2,8,2};
    p.local_begin=4;
    p.layers={{2,{0,4},{0,4},{2.,9.,3.,0.}}};
    p.accepted=1;
    CHECK(!pressure.accept(p));
    p.accepted=4;
    CHECK(pressure.accept(p));
    auto snapshot=pressure.snapshot();
    close(snapshot.layers[0].values[0].mass,13.);
    close(snapshot.layers[0].values[1].mass,9.);
    pressure.restore(snapshot,8);
    p.history={true,{42,3},3,3,12,3};
    p.layers={{2,{0,4},{4,8},{7.,1.,-1.,2.}}};
    rejects(MemoryErrorCode::InvalidPlan,[&]{pressure.accept(p);});
    CHECK(pressure.snapshot().layers[0].end==8);
    p.layers[0].masses[2]=0.;
    CHECK(pressure.accept(p));
    const auto& values=pressure.snapshot().layers[0].values;
    CHECK(values.size()==3);
    close(values[0].mass,13.);
    close(values[1].mass,16.);
}

static void decayed_indexer_test() {
    LayerwisePrefillOptions cfg{4,8,8,4,2,8.,LayerwisePrefillScorer::IndexerRaw};
    cfg.indexer_half_life=2;
    LayerwisePrefillPressure split({42,3},{2},cfg), whole({42,3},{2},cfg);
    LayerwisePrefillAcceptance p{{true,{42,3},1,1,4,1},4,4,0,{1,3},{{2,{0},{0},{3.,5.}}}};
    CHECK(split.accept(p));
    const auto first=split.snapshot();
    close(first.layers[0].values[0].mass,6.5);
    close(first.layers[0].values[0].exposure,1.5);
    p.history={true,{42,3},2,2,8,2};
    p.local_begin=4;
    p.layers={{2,{0,4},{0,4},{2.,9.,3.,0.}}};
    p.accepted=3;
    CHECK(!split.accept(p));
    close(split.snapshot().layers[0].values[0].mass,6.5);
    p.accepted=4;
    CHECK(split.accept(p));
    CHECK(!split.accept(p));
    // Same absolute sample positions, one accept instead of two. Page 4
    // was not visible on the first two rows, but the last zero counts.
    LayerwisePrefillAcceptance all{p.history,8,8,0,{1,3,5,7},
        {{2,{0,4},{0,4},{3.,0.,5.,0.,2.,9.,3.,0.}}}};
    CHECK(whole.accept(all));
    for (auto history:{&split,&whole}) {
        const auto& v=history->snapshot().layers[0].values;
        close(v[0].mass,5.625);
        close(v[0].exposure,1.875);
        close(v[1].mass,4.5);
        close(v[1].exposure,1.5);
        close(v[0].mass/v[0].exposure,v[1].mass/v[1].exposure);
    }
    split.restore(first,4);
    CHECK(split.accept(p));
    // Two segments from one logical page share a single exposure,
    // and an off-device page continues to age at the same rate.
    p.history={true,{42,3},3,3,12,3};
    p.layers={{2,{0,2},{4,4},{2.,3.,4.,5.}}};
    CHECK(split.accept(p));
    const auto saved=split.snapshot();
    close(saved.layers[0].values[0].mass,5.625/4.);
    close(saved.layers[0].values[0].exposure,1.875/4.);
    close(saved.layers[0].values[1].mass,4.5/4.+2.5+9.);
    close(saved.layers[0].values[1].exposure,1.5/4.+1.5);
    cfg.indexer_half_life=0;
    LayerwisePrefillPressure raw({42,3},{2},cfg);
    rejects(MemoryErrorCode::InvalidPlan,[&]{raw.restore(saved,12);});
    cfg.indexer_half_life=4;
    LayerwisePrefillPressure other({42,3},{2},cfg);
    rejects(MemoryErrorCode::InvalidPlan,[&]{other.restore(saved,12);});
    cfg.scorer=LayerwisePrefillScorer::Attention;
    rejects(MemoryErrorCode::InvalidPlan,[&]{LayerwisePrefillPressure invalid({42,3},{2},cfg);});
}

static std::vector<uint64_t> indexer_window(const KvMemStore& policy, const IndexerScores& scores,
                                     const std::vector<uint64_t>& mandatory) {
    if (scores.history != policy.total_tokens() || scores.primary.size() != policy.block_count())
        throw std::invalid_argument("stale QSA history");
    std::vector<uint32_t> required, ids(policy.block_count());
    std::iota(ids.begin(), ids.end(), 0u);
    for (auto id : mandatory) {
        if (id >= ids.size()) throw std::invalid_argument("foreign QSA mandatory page");
        required.push_back(uint32_t(id));
    }
    if (scores.history % policy.config().block_tokens) required.push_back(ids.back());
    auto picked = policy.pick_scored_blocks(ids, scores.ordinals(), policy.query_fixed_blocks(required),
                                             policy.budget_blocks());
    return {picked.begin(), picked.end()};
}

static void picker_test() {
    KvMemStoreConfig cfg;
    cfg.block_tokens=32;
    cfg.select_budget=cfg.prefill_budget=128;
    cfg.gen_budget=64;
    cfg.sink_blocks=cfg.recent_blocks=1;
    KvMemStore policy(cfg);
    policy.register_append(161);
    const IndexerScores scores{161,160,1,{0,1,1,1,1,0},{0,0,1,1,0,0}};
    const auto ids=indexer_window(policy,scores,{4});
    CHECK(ids==std::vector<uint64_t>({0,2,4,5}));
}

// Optional input for tools/polystrata/qsa_parity.py. Test the same native
// logits without a Python or Torch runtime dependency in the library.
static void replay() {
    uint32_t history,first,rows,groups,group,top,page,mode,peak,tie,budget;
    while (std::cin>>history>>first>>rows>>groups>>group>>top>>page>>mode>>peak>>tie>>budget) {
        std::vector<float> data(size_t(rows)*groups);
        for (auto& v:data) CHECK(bool(std::cin>>v));
        IndexerScoring s({group,top,page,IndexerVote(mode),bool(peak),bool(tie)},history,first);
        for (uint32_t r=0;r<rows;++r) s.append(first+r,1,groups,data.data()+size_t(r)*groups);
        const auto check=[](const auto& values) {
            for (double actual:values) { double ref; CHECK(bool(std::cin>>ref)); close(actual,ref); }
        };
        const auto& x=s.scores();
        check(x.primary); check(x.secondary); check(x.ordinals());
        if (budget) {
            KvMemStoreConfig cfg;
            cfg.block_tokens=page;
            cfg.select_budget=cfg.prefill_budget=budget;
            cfg.gen_budget=budget/2;
            cfg.sink_blocks=cfg.recent_blocks=1;
            KvMemStore policy(cfg);
            policy.register_append(history);
            check(indexer_window(policy,x,{}));
        }
        std::cout<<"ok\n";
    }
    CHECK(std::cin.eof());
}

// Replay RawIndexerHistory.accept with a compacted, changing resident set.
static void replay_pressure() {
    LayerwisePrefillOptions cfg{32,128,64,32,8,8.,LayerwisePrefillScorer::IndexerRaw};
    LayerwisePrefillPressure pressure({42,3},{2},cfg);
    uint64_t step=0;
    uint32_t columns;
    while (std::cin>>columns) {
        CHECK(columns>0 && columns<=6);
        const auto local=(columns-1)*32;
        const auto rows=pressure.rows(step*32,32,local);
        LayerwisePrefillMass mass{2,{},{},{}};
        for (uint32_t c=0;c<columns;++c) {
            uint64_t key;
            CHECK(bool(std::cin>>key));
            mass.starts.push_back(c*32);
            mass.history.push_back(key);
        }
        mass.masses.resize(columns*rows.size());
        for (double& value:mass.masses) CHECK(bool(std::cin>>value));
        ++step;
        LayerwisePrefillAcceptance packet{{true,{42,3},step,step,step*32,step},
                                           32,32,local,rows,{std::move(mass)}};
        CHECK(pressure.accept(packet));
        CHECK(!pressure.accept(packet));
        const auto& values=pressure.snapshot().layers.front().values;
        CHECK(values.size()==step);
        for (size_t i=0;i<step;++i) {
            double expected;
            CHECK(bool(std::cin>>expected));
            CHECK(values[i].original_start==32*i);
            close(values[i].mass,expected);
        }
        std::cout<<"ok\n";
    }
    CHECK(std::cin.eof());
}

int main(int argc,char** argv) {
    quota_test();
    score_test();
    pressure_test();
    decayed_indexer_test();
    picker_test();
    if (argc>1 && std::string(argv[1])=="--raw") replay_pressure();
    else if (argc>1) replay();
}
