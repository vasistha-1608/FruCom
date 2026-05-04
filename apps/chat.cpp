#include "core/model/config.h"
#include "core/model/phi3.h"
#include <iostream>
#include <filesystem>
#include "core/ops/ops.h"

namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
    std::string model_dir = "../models";
    if (argc > 1) {
        model_dir = argv[1];
    }

    std::cout << "FruCom Inference Engine v0.3.0" << std::endl;
    std::cout << "Model directory: " << model_dir << std::endl;

    std::string config_path = model_dir + "/config.json";
    if (!fs::exists(config_path)) {
        std::cerr << "Config not found: " << config_path << std::endl;
        std::cerr << "Expected a Hugging Face model directory with config.json" << std::endl;
        std::cerr << "  and .safetensors weight files." << std::endl;
        std::cerr << "Usage: " << argv[0] << " <model_directory>" << std::endl;
        return 1;
    }

    auto config = core::model::ModelConfig::from_json(config_path);
    std::cout << "Config loaded: " << config.num_hidden_layers << " layers, "
              << "hidden_size=" << config.hidden_size << ", "
              << "vocab_size=" << config.vocab_size << std::endl;

    core::model::Phi3Model model(config);
    if (!model.load_weights(model_dir)) {
        std::cerr << "Failed to load model weights." << std::endl;
        return 1;
    }
    std::cout << std::dec << std::endl;

    std::cout << "\nAll weights loaded to GPU. Ready for inference (Milestone 2+)."
              << std::endl;
    return 0;

}
