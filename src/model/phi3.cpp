#include "core/model/phi3.h"
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <stdexcept>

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

            // The file's dtype decides the tensor's dtype. Defaulting here is
            // what silently turns BF16 weights into wrong FP16/FP32 numbers.
            DType dtype = dtype_from_string(info.dtype);

            auto tensor = std::make_unique<Tensor>(info.shape, dtype, name);

            // Cross-check the header against itself: shape * dtype size must
            // equal the byte range the header claims.
            if (tensor->size() != info.data_size) {
                throw std::runtime_error(
                    "Tensor '" + name + "': header is inconsistent -- shape implies " +
                    std::to_string(tensor->size()) + " bytes but data_offsets span " +
                    std::to_string(info.data_size));
            }

            tensor->to_device(data, info.data_size);
            total_params_ += tensor->num_elements();
            total_bytes_ += tensor->size();
            return tensor;
        }
    }
    // Hard failure: a null weight here becomes a null-deref inside a kernel
    // several milestones later, which is far more expensive to debug.
    throw std::runtime_error("Tensor not found in any shard: " + name);
}

std::vector<std::string> Phi3Model::expected_tensor_names() const {
    std::vector<std::string> names;
    names.push_back("model.embed_tokens.weight");
    for (int i = 0; i < config_.num_hidden_layers; i++) {
        std::string prefix = "model.layers." + std::to_string(i) + ".";
        names.push_back(prefix + "input_layernorm.weight");
        names.push_back(prefix + "self_attn.qkv_proj.weight");
        names.push_back(prefix + "self_attn.o_proj.weight");
        names.push_back(prefix + "post_attention_layernorm.weight");
        names.push_back(prefix + "mlp.gate_up_proj.weight");
        names.push_back(prefix + "mlp.down_proj.weight");
    }
    names.push_back("model.norm.weight");
    names.push_back("lm_head.weight");
    return names;
}

bool Phi3Model::load_weights(const std::string& model_dir) {
    std::cout << "\n=== Loading Phi-3 Model ===" << std::endl;

    try {
        auto shard_files = find_shard_files(model_dir);
        if (shard_files.empty()) {
            throw std::runtime_error("No .safetensors files found in: " + model_dir);
        }

        std::cout << "Found " << shard_files.size() << " shard file(s):" << std::endl;
        for (const auto& f : shard_files) {
            std::cout << "  " << fs::path(f).filename().string() << std::endl;
        }

        std::vector<loader::SafeTensorsLoader> loaders(shard_files.size());
        for (size_t i = 0; i < shard_files.size(); i++) {
            if (!loaders[i].load_header(shard_files[i])) {
                throw std::runtime_error("Failed to load shard: " + shard_files[i]);
            }
        }

        // Pre-flight: check every name is present before uploading a single byte.
        // A missing shard should cost a millisecond, not a multi-GB upload that
        // dies partway through.
        auto expected = expected_tensor_names();
        std::vector<std::string> missing;
        for (const auto& name : expected) {
            bool found = false;
            for (const auto& l : loaders) {
                if (l.has_tensor(name)) { found = true; break; }
            }
            if (!found) missing.push_back(name);
        }

        if (!missing.empty()) {
            std::cerr << "\nERROR: " << missing.size() << " of " << expected.size()
                      << " required tensors are missing from " << model_dir << std::endl;
            for (size_t i = 0; i < missing.size() && i < 5; i++) {
                std::cerr << "  " << missing[i] << std::endl;
            }
            if (missing.size() > 5) {
                std::cerr << "  ... and " << (missing.size() - 5) << " more" << std::endl;
            }
            std::cerr << "This usually means a .safetensors shard was not downloaded."
                      << std::endl;
            return false;
        }

        std::cout << "\nAll " << expected.size()
                  << " tensors located. Uploading weights to GPU..." << std::endl;

        embed_tokens_ = load_tensor(loaders, "model.embed_tokens.weight");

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

    } catch (const std::exception& e) {
        std::cerr << "\nERROR: " << e.what() << std::endl;
        return false;
    }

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
    std::cout << "  Weight dtype:     "
              << (embed_tokens_ ? dtype_name(embed_tokens_->dtype()) : "?") << std::endl;
    std::cout << "  Parameters:       " << (total_params_ / 1e6) << "M" << std::endl;
    std::cout << "  VRAM usage:       " << (total_bytes_ / 1024.0 / 1024.0) << " MB"
              << std::endl;
}

} // namespace model
} // namespace core
