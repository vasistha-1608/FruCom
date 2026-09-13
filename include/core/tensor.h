#pragma once
#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>

namespace core {

    enum class DType {
        FLOAT32,  // 4 bytes (Standard C++ float)
        FLOAT16,  // 2 bytes (IEEE half: 5 exponent bits, 10 mantissa bits)
        BFLOAT16  // 2 bytes (8 exponent bits, 7 mantissa bits -- what HF ships)
    };

    size_t dtype_size(DType dtype);
    const char* dtype_name(DType dtype);

    // Parses a safetensors dtype string ("BF16", "F16", "F32").
    // Throws on anything we cannot represent, rather than guessing.
    DType dtype_from_string(const std::string& s);

    class Tensor {
    public:

        Tensor(const std::vector<int64_t>& shape, DType dtype = DType::FLOAT32, const std::string& name = "params");

        ~Tensor();

        // Owns a cudaMalloc: copying would double-free. Movable, not copyable.
        Tensor(const Tensor&) = delete;
        Tensor& operator=(const Tensor&) = delete;
        Tensor(Tensor&& other) noexcept;
        Tensor& operator=(Tensor&& other) noexcept;

        // Both throw on a size mismatch -- a short copy leaves garbage in the
        // tensor and a long one overflows the device buffer.
        void to_device(const void* host_data, size_t size_in_bytes);
        void to_host(void* host_buffer, size_t size_in_bytes) const;

        DType dtype() const { return dtype_; }
        void* device_data() const { return d_data_; }
        size_t size() const { return size_in_bytes_; }
        size_t num_elements() const { return num_elements_; }
        const std::vector<int64_t>& shape() const { return shape_; }
        const std::string& name() const { return name_; }

    private:
        std::string name_;
        std::vector<int64_t> shape_;
        size_t num_elements_ = 0;
        size_t size_in_bytes_ = 0;
        DType dtype_ = DType::FLOAT32;

        void* d_data_ = nullptr;
    };

}
