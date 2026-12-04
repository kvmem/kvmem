#pragma once

#include "kvmem-server-options.h"
#include "ggml-backend.h"
#include <list>
#include <map>

// Own the lists borrowed by llama_model_params until model/context teardown.
struct kvmem_server_devices {
    std::vector<ggml_backend_dev_t> devices;
    std::vector<float> split;
    std::list<std::string> override_patterns;
    std::vector<llama_model_tensor_buft_override> tensor_buft_overrides;

    void apply(const kvmem_server_options & options, llama_model_params & params) {
        if (options.split_mode_set && options.split_mode == LLAMA_SPLIT_MODE_ROW)
            throw std::invalid_argument("KVMem does not support --split-mode row");
        if (!options.device_names.empty()) {
            if (options.device_names != "none") {
                size_t start = 0;
                while (start <= options.device_names.size()) {
                    const auto end = options.device_names.find(',', start);
                    const auto name = options.device_names.substr(start, end == std::string::npos ? end : end - start);
                    auto * dev = ggml_backend_dev_by_name(name.c_str());
                    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU)
                        throw std::invalid_argument("invalid --device: " + name + "; see --list-devices");
                    if (std::find(devices.begin(), devices.end(), dev) != devices.end())
                        throw std::invalid_argument("--device contains a duplicate device");
                    devices.push_back(dev);
                    if (end == std::string::npos) break;
                    start = end + 1;
                }
            }
            devices.push_back(nullptr);
            params.devices = devices.data();
        }
        if (options.main_gpu_set) params.main_gpu = options.main_gpu;
        if (options.split_mode_set) params.split_mode = options.split_mode;
        if (!options.tensor_split.empty()) {
            if (options.tensor_split.size() >= llama_max_devices())
                throw std::invalid_argument("too many --tensor-split proportions");
            split = options.tensor_split;
            split.resize(llama_max_devices(), 0);
            params.tensor_split = split.data();
        }
        // Multi-GPU remains opt-in. Layer and tensor modes both use one shared
        // logical KV window, but tensor delegates physical shards to Meta.
        size_t count = devices.empty() ? 0 : devices.size() - 1;
        if (count > 1) {
            if (params.split_mode != LLAMA_SPLIT_MODE_LAYER && params.split_mode != LLAMA_SPLIT_MODE_TENSOR)
                throw std::invalid_argument("multiple --device entries require --split-mode layer or tensor");
            if (params.n_gpu_layers != -2)
                throw std::invalid_argument("multiple GPUs require --gpu-layers all in this release");
            if (!options.tensor_split.empty() && options.tensor_split.size() != count)
                throw std::invalid_argument("--tensor-split must have one proportion per --device");
            for (size_t i = 0; i < count; ++i) {
                auto * reg = ggml_backend_dev_backend_reg(devices[i]);
                if (std::string(ggml_backend_reg_name(reg)) != "CUDA")
                    throw std::invalid_argument("multi-GPU layer/tensor currently requires CUDA devices from one backend");
            }
        } else if (count == 1 && params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::invalid_argument("--split-mode tensor requires at least two explicit CUDA devices");
        } else if (options.tensor_split.size() > 1) {
            throw std::invalid_argument("multiple --tensor-split proportions require an explicit multi-GPU --device list");
        }
        if (devices.empty()) {
            size_t discrete = 0, integrated = 0, rpc = 0;
            std::vector<std::string> ids;
            ggml_backend_reg_t integrated_backend = nullptr;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto * dev = ggml_backend_dev_get(i);
                const auto type = ggml_backend_dev_type(dev);
                auto * reg = ggml_backend_dev_backend_reg(dev);
                if (type == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    if (std::string(ggml_backend_reg_name(reg)) == "RPC") { ++rpc; continue; }
                    ggml_backend_dev_props props{};
                    ggml_backend_dev_get_props(dev, &props);
                    if (props.device_id) {
                        if (std::find(ids.begin(), ids.end(), props.device_id) != ids.end()) continue;
                        ids.emplace_back(props.device_id);
                    }
                    ++discrete;
                } else if (type == GGML_BACKEND_DEVICE_TYPE_IGPU &&
                           (!integrated_backend || integrated_backend == reg)) {
                    integrated_backend = reg;
                    ++integrated;
                }
            }
            count = rpc + (discrete ? discrete : integrated);
        }
        if (devices.empty() && count > 1 && params.n_gpu_layers != 0 && params.split_mode != LLAMA_SPLIT_MODE_NONE)
            throw std::invalid_argument("select multi-GPU explicitly with --device CUDA0,CUDA1 --split-mode layer|tensor --gpu-layers all");
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && count < 2)
            throw std::invalid_argument("--split-mode tensor requires at least two explicit CUDA devices");
        override_patterns.clear();
        tensor_buft_overrides.clear();
        if (!options.tensor_overrides.empty()) {
            std::map<std::string, ggml_backend_buffer_type_t> buft_list;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                auto * dev = ggml_backend_dev_get(i);
                auto * buft = ggml_backend_dev_buffer_type(dev);
                if (buft) {
                    buft_list[ggml_backend_buft_name(buft)] = buft;
                }
            }
            if (auto * cpu_buft = ggml_backend_cpu_buffer_type()) {
                buft_list.try_emplace(ggml_backend_buft_name(cpu_buft), cpu_buft);
            }
            for (const auto & item : options.tensor_overrides) {
                const auto it = buft_list.find(item.second);
                if (it == buft_list.end()) {
                    std::string avail;
                    for (const auto & kv : buft_list) {
                        if (!avail.empty()) avail += ", ";
                        avail += kv.first;
                    }
                    throw std::invalid_argument("unknown --override-tensor buffer type: " + item.second +
                                                (avail.empty() ? "" : " (available: " + avail + ")"));
                }
                override_patterns.push_back(item.first);
                tensor_buft_overrides.push_back({override_patterns.back().c_str(), it->second});
            }
        }
        if (options.n_cpu_moe > 0) {
            auto * cpu_buft = ggml_backend_cpu_buffer_type();
            for (int i = 0; i < options.n_cpu_moe; ++i) {
                override_patterns.push_back("blk\\." + std::to_string(i) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
                tensor_buft_overrides.push_back({override_patterns.back().c_str(), cpu_buft});
            }
        }
        if (options.cpu_moe) {
            override_patterns.emplace_back("\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
            tensor_buft_overrides.push_back({override_patterns.back().c_str(), ggml_backend_cpu_buffer_type()});
        }
        if (!tensor_buft_overrides.empty()) {
            tensor_buft_overrides.push_back({nullptr, nullptr});
            params.tensor_buft_overrides = tensor_buft_overrides.data();
        }
    }
};
