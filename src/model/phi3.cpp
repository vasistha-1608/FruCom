#include "core/model/phi3.h"
#include <filesystem>
#include <algorithm>
#include <iostream>

namespace fs = std::filesystem;

namespace core {
namespace model {

Phi3Model::Phi3Model(const ModelConfig& config) : config_(config) {
    layers_.resize(config_.num_hidden_layers);
}

std::vector<std::string> Phi3Model::find_shard_files(const std::string& model_dir) {
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(model_dir)) {
        if (entry.path().extension() == ".safetensors") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

std::unique_ptr<Tensor> Phi3Model::load_tensor(
    std::vector<loader::SafeTensorsLoader>& loaders,
    const std::string& name
) {
    for (auto& loader : loaders) {
        void* data = loader.get_tensor_data(name);
        if (data) {
            auto info = loader.get_tensor_info(name);
            auto tensor = std::make_unique<Tensor>(info.shape, name);
            tensor->to_device(data, info.data_size);
            total_params_ += info.data_size / 2;
            total_bytes_ += info.data_size;
            return tensor;
        }
    }
    std::cerr << "WARNING: Tensor not found in any shard: " << name << std::endl;
    return nullptr;
}

bool Phi3Model::load_weights(const std::string& model_dir) {
    std::cout << "\n=== Loading Phi-3 Model ===" << std::endl;

    auto shard_files = find_shard_files(model_dir);
    if (shard_files.empty()) {
        std::cerr << "No .safetensors files found in: " << model_dir << std::endl;
        return false;
    }

    std::cout << "Found " << shard_files.size() << " shard file(s):" << std::endl;
    for (const auto& f : shard_files) {
        std::cout << "  " << fs::path(f).filename().string() << std::endl;
    }

    std::vector<loader::SafeTensorsLoader> loaders(shard_files.size());
    for (size_t i = 0; i < shard_files.size(); i++) {
        if (!loaders[i].load_header(shard_files[i])) {
            std::cerr << "Failed to load shard: " << shard_files[i] << std::endl;
            return false;
        }
    }

    std::cout << "\nUploading weights to GPU...\n" << std::endl;

    embed_tokens_ = load_tensor(loaders, "model.embed_tokens.weight");
    if (!embed_tokens_) return false;

    for (int i = 0; i < config_.num_hidden_layers; i++) {
        std::string prefix = "model.layers." + std::to_string(i) + ".";

        layers_[i].input_layernorm =
            load_tensor(loaders, prefix + "input_layernorm.weight");
        layers_[i].attn.qkv_proj =
            load_tensor(loaders, prefix + "self_attn.qkv_proj.weight");
        layers_[i].attn.o_proj =
            load_tensor(loaders, prefix + "self_attn.o_proj.weight");
        layers_[i].post_attention_layernorm =
            load_tensor(loaders, prefix + "post_attention_layernorm.weight");
        layers_[i].mlp.gate_up_proj =
            load_tensor(loaders, prefix + "mlp.gate_up_proj.weight");
        layers_[i].mlp.down_proj =
            load_tensor(loaders, prefix + "mlp.down_proj.weight");
    }

    final_norm_ = load_tensor(loaders, "model.norm.weight");
    lm_head_ = load_tensor(loaders, "lm_head.weight");

    std::cout << "\n=== Loading Complete ===" << std::endl;
    print_summary();

    return true;
}

void Phi3Model::print_summary() const {
    std::cout << "\nModel Summary:" << std::endl;
    std::cout << "  Architecture:     Phi-3" << std::endl;
    std::cout << "  Hidden size:      " << config_.hidden_size << std::endl;
    std::cout << "  Layers:           " << config_.num_hidden_layers << std::endl;
    std::cout << "  Attention heads:  " << config_.num_attention_heads << std::endl;
    std::cout << "  KV heads:         " << config_.num_key_value_heads << std::endl;
    std::cout << "  Vocab size:       " << config_.vocab_size << std::endl;
    std::cout << "  Max context:      " << config_.max_position_embeddings << std::endl;
    std::cout << "  Parameters:       " << (total_params_ / 1e6) << "M" << std::endl;
    std::cout << "  VRAM usage:       " << (total_bytes_ / 1024.0 / 1024.0) << " MB"
              << std::endl;
}

} // namespace model
} // namespace core
