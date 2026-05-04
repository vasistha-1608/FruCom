#pragma once
#include <string>
#include <cstdint>

namespace core {
namespace model {

struct ModelConfig {
    int hidden_size;
    int intermediate_size;
    int num_hidden_layers;
    int num_attention_heads;
    int num_key_value_heads;
    int vocab_size;
    int max_position_embeddings;
    float rms_norm_eps;
    float rope_theta;

    int head_dim() const { return hidden_size / num_attention_heads; }

    static ModelConfig from_json(const std::string& filepath);
};

} // namespace model
} // namespace core
