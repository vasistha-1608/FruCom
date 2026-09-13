#pragma once
#include "core/tensor.h"

namespace core {
namespace ops {

    // output = input / sqrt(mean(input^2) + eps) * weight, row-wise.
    // input/output must be 2-D [num_tokens, hidden_dim] and share a dtype;
    // weight must be [hidden_dim]. FP16 and BF16 are supported.
    void rms_norm(Tensor& output, const Tensor& input, const Tensor& weight, float eps);

}
}
