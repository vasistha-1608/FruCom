#include "core/model/config.h"
#include "core/common/json.hpp"
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;

namespace core {
namespace model {

ModelConfig ModelConfig::from_json(const std::string& filepath) {
    std::ifstream f(filepath);
    if (!f.is_open()) {
        throw std::runtime_error("Cannot open config file: " + filepath);
    }

    auto j = json::parse(f);

    ModelConfig config;
    config.hidden_size = j.value("hidden_size", 3072);
    config.intermediate_size = j.value("intermediate_size", 8192);
    config.num_hidden_layers = j.value("num_hidden_layers", 32);
    config.num_attention_heads = j.value("num_attention_heads", 32);
    config.num_key_value_heads = j.value("num_key_value_heads", 32);
    config.vocab_size = j.value("vocab_size", 32064);
    config.max_position_embeddings = j.value("max_position_embeddings", 4096);
    config.rms_norm_eps = j.value("rms_norm_eps", 1e-5f);
    config.rope_theta = j.value("rope_theta", 10000.0f);

    return config;
}

} // namespace model
} // namespace core
