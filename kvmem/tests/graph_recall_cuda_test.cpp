#include "kvmem/page_softmax_cuda.hpp"
#include "kvmem/raw_kv_store.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
} // namespace

int main() {
    try {
        cudaDeviceProp props{};
        if(cudaGetDeviceProperties(&props,0)!=cudaSuccess) throw std::runtime_error("qualification GPU unavailable");
        std::cout<<"functional qualification: "<<props.name<<'\n';
        kvmem::PageSoftmaxCuda scorer(0);
        struct Shape { uint32_t blocks,rows,dim,qheads,kvheads; };
        for(const auto aggregation : {kvmem::GqaScoreAggregation::Mean,kvmem::GqaScoreAggregation::Max})
        for(const auto shape:{Shape{7,129,256,8,2},Shape{8192,2,64,4,1},
            Shape{8193,2,64,4,1},Shape{32769,1,64,2,1}}) {
            constexpr uint32_t layers=2;
            const auto kw=shape.kvheads*shape.dim,qw=shape.qheads*shape.dim;
            kvmem::RawKvStore keys({layers,kw,0,4});
            std::vector<float> key(kw);
            for(uint32_t l=0;l<layers;++l) for(uint32_t b=0;b<shape.blocks;++b) {
                for(uint32_t d=0;d<kw;++d) key[d]=float(int((b*13+d*7+l*11)%101)-50)/16;
                keys.write_layer_mean_sum(b*4,4,l,key.data());
            }
            std::vector<float> query(size_t(layers)*shape.rows*qw);
            for(size_t d=0;d<query.size();++d) query[d]=float(int((d*17)%127)-63)/32;
            const uint32_t counts[]{shape.rows,shape.rows};
            auto frame=kvmem::query_score_frame(uint64_t(shape.blocks)*4,4,3,1,1,{0,shape.blocks-1});
            kvmem::PageQueryView view{query.data(),counts,layers,shape.rows,shape.qheads,shape.kvheads,shape.dim};
            const auto expected=kvmem::page_softmax_scores(keys,view,frame,aggregation);
            const auto actual=scorer.score(keys,view,frame,aggregation);
            if (shape.blocks==7 && aggregation==kvmem::GqaScoreAggregation::Mean) {
                // Reference: reduce one row and one layer independently on CPU.
                // 129 rows crosses two CUDA tile boundaries.
                std::vector<double> peaks,reference(shape.blocks);
                size_t transferred=0;
                const auto native=scorer.score_with_peaks(keys,view,frame,aggregation,&peaks,&transferred);
                if (native!=actual || peaks.size()!=actual.size() ||
                    transferred!=(1+layers*3)*(shape.blocks-2)*sizeof(float))
                    throw std::runtime_error("dual reduction changed native scores or transfer size");
                for (uint32_t l=0;l<layers;++l) {
                    uint32_t active[layers]={};
                    active[l]=1;
                    std::vector<double> best(shape.blocks);
                    for (uint32_t r=0;r<shape.rows;++r) {
                        auto one=view;
                        one.layer_rows=active;
                        one.data=query.data()+size_t(r)*qw;
                        const auto mass=kvmem::page_softmax_scores(keys,one,frame);
                        for (size_t j=0;j<mass.size();++j) best[j]=std::max(best[j],mass[j]);
                    }
                    for (size_t j=0;j<best.size();++j) reference[j]+=best[j]/layers;
                }
                for (size_t j=0;j<peaks.size();++j)
                    if (std::abs(peaks[j]-reference[j])>2e-6+reference[j]*3e-5)
                        throw std::runtime_error("Query row peak differs from CPU reference");
            }
            if(shape.blocks==7) {
                const auto bytes=kvmem::PageSoftmaxCuda::workspace_bytes(shape.blocks,shape.qheads,shape.kvheads,shape.dim);
                void* workspace=nullptr;
                if(cudaMalloc(&workspace,bytes)!=cudaSuccess) throw std::runtime_error("planned test workspace unavailable");
                {
                    kvmem::PageSoftmaxCuda borrowed(0,workspace,bytes,shape.blocks,shape.qheads,shape.kvheads,shape.dim);
                    const auto planned=borrowed.score(keys,view,frame,aggregation);
                    for(size_t i=0;i<planned.size();++i)
                        if(std::abs(planned[i]-expected[i])>2e-6+expected[i]*3e-5)
                            throw std::runtime_error("planned workspace differs from FP64 oracle");
                }
                cudaFree(workspace);
            }
            double worst=0;
            for(size_t b=0;b<actual.size();++b) {
                const auto error=std::abs(actual[b]-expected[b]);
                worst=std::max(worst,error);
                if(!std::isfinite(actual[b]) || error>2e-6+expected[b]*3e-5)
                    throw std::runtime_error("CUDA page softmax differs from represented-input FP64 oracle");
            }
            const auto mass=std::accumulate(actual.begin(),actual.end(),0.);
            if(std::abs(mass-shape.rows)>shape.rows*2e-5) throw std::runtime_error("CUDA softmax mass was lost");
            std::cout<<"agg="<<int(aggregation)<<" pages="<<shape.blocks<<" rows="<<shape.rows<<" D="<<shape.dim
                <<" worst_abs="<<worst<<" workspace="<<scorer.device_bytes()<<'\n';
        }
        // Verify split-residency GPU Mean-K Key Reservoir parity, epoch invalidation,
        // and clean release/fallback when disabled or exceeding reservoir_limit_bytes.
        {
            constexpr uint32_t layers=2, kw=64, qw=128, dim=64, qheads=2, kvheads=1, rows=2;
            kvmem::RawKvStore keys({layers,kw,0,4});
            std::vector<float> key(kw);
            for(uint32_t l=0;l<layers;++l) for(uint32_t b=0;b<32;++b) {
                for(uint32_t d=0;d<kw;++d) key[d]=float(int((b*19+d*5+l*13)%97)-48)/16;
                keys.write_layer_mean_sum(b*4,4,l,key.data());
            }
            std::vector<float> query(size_t(layers)*rows*qw);
            for(size_t d=0;d<query.size();++d) query[d]=float(int((d*11)%113)-56)/32;
            const uint32_t counts[]{rows,rows};
            auto frame=kvmem::query_score_frame(32*4,4,8,1,1,{0,31});
            kvmem::PageQueryView view{query.data(),counts,layers,rows,qheads,kvheads,dim};

            set_env_var("KVMEM_KEY_RESERVOIR_MIB", "0");
            kvmem::PageSoftmaxCuda disabled(0);
            const auto off_scores=disabled.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);

            // Invalid/negative/overflow env values must be ignored (keep 64 MiB default).
            for (const char* bad_env : {"", "-1", "abc", "12abc", "999999999999999999999999999"}) {
                set_env_var("KVMEM_KEY_RESERVOIR_MIB", bad_env);
                kvmem::PageSoftmaxCuda fallback_default(0);
                if (fallback_default.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean)!=off_scores ||
                    fallback_default.device_bytes()<=disabled.device_bytes())
                    throw std::runtime_error(std::string("invalid KVMEM_KEY_RESERVOIR_MIB not ignored: ")+bad_env);
            }

            // Confirm the default (and negative-env fallback) cap is 64 MiB (not 192 MiB
            // or wrapped UINT64_MAX): after sink/recent exclusion, 134 enabled blocks *
            // 64 layers * 4096 * 2 B = 67 MiB > 64 MiB.
            {
                constexpr uint32_t cap_layers=64, cap_blocks=136, cap_dim=64, cap_kvheads=64, cap_qheads=64;
                constexpr uint32_t cap_kw=cap_kvheads*cap_dim, cap_qw=cap_qheads*cap_dim;
                kvmem::RawKvStore cap_keys({cap_layers,cap_kw,0,4});
                std::vector<float> cap_k(cap_kw, 0.25f);
                for(uint32_t l=0;l<cap_layers;++l) for(uint32_t b=0;b<cap_blocks;++b) {
                    cap_k[0]=float(int((b*7+l*3)%29)-14)/16.f;
                    cap_keys.write_layer_mean_sum(b*4,4,l,cap_k.data());
                }
                std::vector<float> cap_q(size_t(cap_layers)*cap_qw, 0.125f);
                std::vector<uint32_t> cap_counts(cap_layers, 1);
                auto cap_frame=kvmem::query_score_frame(uint64_t(cap_blocks)*4,4,8,1,1,{0,cap_blocks-1});
                kvmem::PageQueryView cap_view{cap_q.data(),cap_counts.data(),cap_layers,1,cap_qheads,cap_kvheads,cap_dim};

                set_env_var("KVMEM_KEY_RESERVOIR_MIB", "0");
                kvmem::PageSoftmaxCuda cap_off(0);
                const auto cap_off_scores=cap_off.score(cap_keys,cap_view,cap_frame,kvmem::GqaScoreAggregation::Mean);

                set_env_var("KVMEM_KEY_RESERVOIR_MIB", nullptr);
                kvmem::PageSoftmaxCuda cap_def(0);
                const auto cap_def_scores=cap_def.score(cap_keys,cap_view,cap_frame,kvmem::GqaScoreAggregation::Mean);
                if (cap_def_scores!=cap_off_scores || cap_def.device_bytes()!=cap_off.device_bytes())
                    throw std::runtime_error("default reservoir cap did not enforce 64 MiB limit");

                set_env_var("KVMEM_KEY_RESERVOIR_MIB", "-1");
                kvmem::PageSoftmaxCuda cap_neg(0);
                const auto cap_neg_scores=cap_neg.score(cap_keys,cap_view,cap_frame,kvmem::GqaScoreAggregation::Mean);
                if (cap_neg_scores!=cap_off_scores || cap_neg.device_bytes()!=cap_off.device_bytes())
                    throw std::runtime_error("negative KVMEM_KEY_RESERVOIR_MIB bypassed 64 MiB limit");
            }

            set_env_var("KVMEM_KEY_RESERVOIR_MIB", "1");
            kvmem::PageSoftmaxCuda capped(0);
            const auto on_first=capped.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);
            const auto on_hit=capped.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);
            if (on_first!=off_scores || on_hit!=off_scores)
                throw std::runtime_error("reservoir scores differ from uncached streaming path");
            const size_t with_res_bytes=capped.device_bytes();
            if (with_res_bytes<=disabled.device_bytes())
                throw std::runtime_error("expected reservoir to allocate under 1 MiB cap");

            // Epoch mutation (truncate + rewrite) must invalidate cached reservoir entries.
            keys.truncate_to(16*4);
            for(uint32_t l=0;l<layers;++l) for(uint32_t b=16;b<32;++b) {
                for(uint32_t d=0;d<kw;++d) key[d]=float(int((b*23+d*3+l*7)%89)-44)/16;
                keys.write_layer_mean_sum(b*4,4,l,key.data());
            }
            const auto after_mut_on=capped.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);
            const auto after_mut_off=disabled.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);
            if (after_mut_on!=after_mut_off)
                throw std::runtime_error("reservoir failed to invalidate after mean_epoch mutation");

            // Exceeding the 1 MiB cap must release the idle reservoir BEFORE required
            // workspace growth and fall back cleanly to uncached streaming.
            constexpr uint32_t big_blocks=8192; // 8192 * 2 layers * 64 * 2 B = 2 MiB > 1 MiB cap
            kvmem::RawKvStore big_keys({layers,kw,0,4});
            for(uint32_t l=0;l<layers;++l) for(uint32_t b=0;b<big_blocks;++b) {
                for(uint32_t d=0;d<kw;++d) key[d]=float(int((b*7+d*13+l*5)%83)-41)/16;
                big_keys.write_layer_mean_sum(b*4,4,l,key.data());
            }
            auto big_frame=kvmem::query_score_frame(uint64_t(big_blocks)*4,4,8,1,1,{0,big_blocks-1});
            const auto big_capped=capped.score(big_keys,view,big_frame,kvmem::GqaScoreAggregation::Mean);
            const auto big_disabled=disabled.score(big_keys,view,big_frame,kvmem::GqaScoreAggregation::Mean);
            if (big_capped!=big_disabled)
                throw std::runtime_error("cap-exceeded reservoir fallback differs from uncached path");
            if (capped.device_bytes()!=disabled.device_bytes())
                throw std::runtime_error("idle reservoir was not released after exceeding cap");

            // Shrinking back below the cap must cleanly re-enable and repopulate the reservoir.
            const auto reenabled_first=capped.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);
            const auto reenabled_hit=capped.score(keys,view,frame,kvmem::GqaScoreAggregation::Mean);
            if (reenabled_first!=after_mut_off || reenabled_hit!=after_mut_off)
                throw std::runtime_error("reservoir parity failed after shrinking back under cap");
            if (capped.device_bytes()<=disabled.device_bytes())
                throw std::runtime_error("reservoir failed to re-allocate after shrinking back under cap");

            set_env_var("KVMEM_KEY_RESERVOIR_MIB", nullptr);
            std::cout<<"reservoir parity, 64 MiB default cap, epoch invalidation, release and re-enable passed\n";
        }
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
