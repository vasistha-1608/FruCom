#include "core/tensor.h"
#include "core/common/cuda_check.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <iostream>
#include <utility>

namespace core {

    size_t dtype_size(DType dtype) {
        switch (dtype) {
            case DType::FLOAT32:  return 4;
            case DType::FLOAT16:  return 2;
            case DType::BFLOAT16: return 2;
        }
        throw std::runtime_error("dtype_size: unknown DType");
    }

    const char* dtype_name(DType dtype) {
        switch (dtype) {
            case DType::FLOAT32:  return "F32";
            case DType::FLOAT16:  return "F16";
            case DType::BFLOAT16: return "BF16";
        }
        return "?";
    }

    DType dtype_from_string(const std::string& s) {
        if (s == "BF16") return DType::BFLOAT16;
        if (s == "F16")  return DType::FLOAT16;
        if (s == "F32")  return DType::FLOAT32;
        // Deliberately fatal: silently guessing here is how BF16 weights end up
        // being read as FP16, which produces plausible-looking garbage.
        throw std::runtime_error("Unsupported safetensors dtype: '" + s + "'");
    }

    static size_t get_element_count(const std::vector<int64_t>& shape) {
        size_t count = 1;
        for (auto dim : shape) {
            if (dim < 0) throw std::runtime_error("Tensor: negative dimension");
            count *= static_cast<size_t>(dim);
        }
        return count;
    }

    Tensor::Tensor(const std::vector<int64_t>& shape, DType dtype, const std::string& name)
        : name_(name), shape_(shape), dtype_(dtype) {

        num_elements_ = get_element_count(shape);
        size_in_bytes_ = num_elements_ * dtype_size(dtype);

        if (size_in_bytes_ == 0) {
            throw std::runtime_error("Tensor '" + name_ + "': zero-sized allocation");
        }

        cudaError_t err = cudaMalloc(&d_data_, size_in_bytes_);
        if (err != cudaSuccess) {
            // Out-of-memory is the expected failure on a 6-8GB card, so name the
            // tensor and its size rather than just reporting "out of memory".
            throw std::runtime_error(
                "Failed to allocate " + std::to_string(size_in_bytes_ / 1024 / 1024) +
                " MB on GPU for '" + name_ + "': " + cudaGetErrorString(err));
        }
    }

    Tensor::~Tensor() {
        if (d_data_) {
            cudaFree(d_data_);
        }
    }

    Tensor::Tensor(Tensor&& other) noexcept
        : name_(std::move(other.name_)),
          shape_(std::move(other.shape_)),
          num_elements_(other.num_elements_),
          size_in_bytes_(other.size_in_bytes_),
          dtype_(other.dtype_),
          d_data_(other.d_data_) {
        other.d_data_ = nullptr;
        other.num_elements_ = 0;
        other.size_in_bytes_ = 0;
    }

    Tensor& Tensor::operator=(Tensor&& other) noexcept {
        if (this != &other) {
            if (d_data_) cudaFree(d_data_);
            name_ = std::move(other.name_);
            shape_ = std::move(other.shape_);
            num_elements_ = other.num_elements_;
            size_in_bytes_ = other.size_in_bytes_;
            dtype_ = other.dtype_;
            d_data_ = other.d_data_;
            other.d_data_ = nullptr;
            other.num_elements_ = 0;
            other.size_in_bytes_ = 0;
        }
        return *this;
    }

    void Tensor::to_device(const void* host_data, size_t size_in_bytes) {
        if (size_in_bytes != size_in_bytes_) {
            throw std::runtime_error(
                "Tensor '" + name_ + "' upload size mismatch: expected " +
                std::to_string(size_in_bytes_) + " bytes, got " +
                std::to_string(size_in_bytes));
        }
        CUDA_CHECK(cudaMemcpy(d_data_, host_data, size_in_bytes, cudaMemcpyHostToDevice));
    }

    void Tensor::to_host(void* host_buffer, size_t size_in_bytes) const {
        if (size_in_bytes != size_in_bytes_) {
            throw std::runtime_error(
                "Tensor '" + name_ + "' download size mismatch: expected " +
                std::to_string(size_in_bytes_) + " bytes, got " +
                std::to_string(size_in_bytes));
        }
        CUDA_CHECK(cudaMemcpy(host_buffer, d_data_, size_in_bytes, cudaMemcpyDeviceToHost));
    }

}
