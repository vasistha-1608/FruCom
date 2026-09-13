#include "core/ops/ops.h"
#include <stdexcept>
#include <string>

extern "C" void launch_rms_norm_fp16(void* out, const void* in, const void* w, int rows, int cols, float eps);
extern "C" void launch_rms_norm_bf16(void* out, const void* in, const void* w, int rows, int cols, float eps);

namespace core {
namespace ops {

    void rms_norm(Tensor& output, const Tensor& input, const Tensor& weight, float eps) {
        if (input.shape() != output.shape()) {
            throw std::runtime_error("rms_norm: input and output shapes differ");
        }
        if (input.shape().size() != 2) {
            throw std::runtime_error(
                "rms_norm: expected a 2-D [tokens, hidden] input, got " +
                std::to_string(input.shape().size()) + " dims");
        }
        if (input.dtype() != output.dtype() || input.dtype() != weight.dtype()) {
            throw std::runtime_error(
                std::string("rms_norm: dtype mismatch (input=") + dtype_name(input.dtype()) +
                ", weight=" + dtype_name(weight.dtype()) +
                ", output=" + dtype_name(output.dtype()) + ")");
        }

        int64_t rows = input.shape()[0];
        int64_t cols = input.shape()[1];

        if (weight.num_elements() != static_cast<size_t>(cols)) {
            throw std::runtime_error(
                "rms_norm: weight has " + std::to_string(weight.num_elements()) +
                " elements, expected " + std::to_string(cols));
        }

        switch (input.dtype()) {
            case DType::FLOAT16:
                launch_rms_norm_fp16(output.device_data(), input.device_data(),
                                     weight.device_data(), static_cast<int>(rows),
                                     static_cast<int>(cols), eps);
                break;
            case DType::BFLOAT16:
                launch_rms_norm_bf16(output.device_data(), input.device_data(),
                                     weight.device_data(), static_cast<int>(rows),
                                     static_cast<int>(cols), eps);
                break;
            default:
                throw std::runtime_error(
                    std::string("rms_norm: unsupported dtype ") + dtype_name(input.dtype()));
        }
    }

}
}
