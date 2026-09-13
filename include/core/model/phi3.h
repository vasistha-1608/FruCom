#pragma once
#include "core/model/config.h"
#include "core/tensor.h"
#include "core/loader/safetensors.h"
#include <memory>
#include <vector>
#include <string>

namespace core {
namespace model {

struct AttentionWeights {
    std::unique_ptr<Tensor> qkv_proj;
    std::unique_ptr<Tensor> o_proj;
};

struct MLPWeights {
    std::unique_ptr<Tensor> gate_up_proj;
    std::unique_ptr<Tensor> down_proj;
};

struct TransformerLayer {
    std::unique_ptr<Tensor> input_layernorm;
    AttentionWeights attn;
    std::unique_ptr<Tensor> post_attention_layernorm;
    MLPWeights mlp;
};

class Phi3Model {
public:
    explicit Phi3Model(const ModelConfig& config);

    bool load_weights(const std::string& model_dir);
    void print_summary() const;

    const ModelConfig& config() const { return config_; }

private:
    ModelConfig config_;

    std::unique_ptr<Tensor> embed_tokens_;
    std::vector<TransformerLayer> layers_;
    std::unique_ptr<Tensor> final_norm_;
    std::unique_ptr<Tensor> lm_head_;

    std::unique_ptr<Tensor> load_tensor(
        std::vector<loader::SafeTensorsLoader>& loaders,
        const std::string& name
    );

    std::vector<std::string> find_shard_files(const std::string& model_dir);

    // Every tensor name this model needs, in load order.
    std::vector<std::string> expected_tensor_names() const;

    size_t total_params_ = 0;
    size_t total_bytes_ = 0;
};

} // namespace model
} // namespace core
