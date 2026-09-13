// Validates the RMSNorm kernel against a NumPy reference.
//
// Regenerate the reference data with:  python tests/gen_rmsnorm_ref.py
//
// This exists so the kernel can be rewritten (parallel reduction, vectorized
// loads, fused residual) with something other than hope confirming it still
// computes RMSNorm.

#include "core/tensor.h"
#include "core/ops/ops.h"

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum : int32_t { DTYPE_F16 = 0, DTYPE_BF16 = 1 };

struct Case {
    core::DType dtype;
    int rows;
    int cols;
    float eps;
    std::vector<uint16_t> input_bits;
    std::vector<uint16_t> weight_bits;
    std::vector<float> expected;
};

float bits_to_float(core::DType dtype, uint16_t bits) {
    if (dtype == core::DType::BFLOAT16) {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

template <typename T>
void read_exact(std::ifstream& f, std::vector<T>& dst, size_t count, const char* what) {
    dst.resize(count);
    f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!f) throw std::runtime_error(std::string("Truncated reference file while reading ") + what);
}

std::vector<Case> load_cases(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error(
            "Cannot open " + path + "\n  Run: python tests/gen_rmsnorm_ref.py");
    }

    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "RMSN", 4) != 0) {
        throw std::runtime_error("Bad magic in " + path);
    }

    int32_t version = 0, num_cases = 0;
    f.read(reinterpret_cast<char*>(&version), sizeof(version));
    f.read(reinterpret_cast<char*>(&num_cases), sizeof(num_cases));
    if (!f || version != 1) throw std::runtime_error("Unsupported reference format version");

    std::vector<Case> cases;
    for (int i = 0; i < num_cases; i++) {
        int32_t dtype_id = 0, rows = 0, cols = 0;
        float eps = 0.0f;
        f.read(reinterpret_cast<char*>(&dtype_id), sizeof(dtype_id));
        f.read(reinterpret_cast<char*>(&rows), sizeof(rows));
        f.read(reinterpret_cast<char*>(&cols), sizeof(cols));
        f.read(reinterpret_cast<char*>(&eps), sizeof(eps));
        if (!f) throw std::runtime_error("Truncated reference file in case header");

        Case c;
        c.dtype = (dtype_id == DTYPE_BF16) ? core::DType::BFLOAT16 : core::DType::FLOAT16;
        c.rows = rows;
        c.cols = cols;
        c.eps = eps;

        const size_t n = static_cast<size_t>(rows) * cols;
        read_exact(f, c.input_bits, n, "input");
        read_exact(f, c.weight_bits, static_cast<size_t>(cols), "weight");
        read_exact(f, c.expected, n, "expected");

        cases.push_back(std::move(c));
    }
    return cases;
}

// bf16 carries 8 mantissa bits, fp16 carries 11, so they need different bars.
// These are ~2 ULP of the respective format -- tight enough to catch a wrong
// reduction or a missing epsilon, loose enough to permit a different summation
// order once the kernel is parallelized.
double rel_tolerance(core::DType dtype) {
    return dtype == core::DType::BFLOAT16 ? 1.0 / 128.0 : 1.0 / 512.0;
}

bool run_case(const Case& c, int index) {
    std::vector<int64_t> shape = {c.rows, c.cols};
    std::vector<int64_t> wshape = {c.cols};

    core::Tensor input(shape, c.dtype, "test_input");
    core::Tensor weight(wshape, c.dtype, "test_weight");
    core::Tensor output(shape, c.dtype, "test_output");

    input.to_device(c.input_bits.data(), c.input_bits.size() * sizeof(uint16_t));
    weight.to_device(c.weight_bits.data(), c.weight_bits.size() * sizeof(uint16_t));

    core::ops::rms_norm(output, input, weight, c.eps);

    std::vector<uint16_t> got_bits(c.input_bits.size());
    output.to_host(got_bits.data(), got_bits.size() * sizeof(uint16_t));

    const double rtol = rel_tolerance(c.dtype);
    const double atol = 1e-3;

    double worst = 0.0;
    size_t worst_at = 0;
    size_t failures = 0;

    for (size_t i = 0; i < got_bits.size(); i++) {
        double got = bits_to_float(c.dtype, got_bits[i]);
        double want = c.expected[i];
        double diff = std::fabs(got - want);
        double bar = atol + rtol * std::fabs(want);

        if (diff > worst) { worst = diff; worst_at = i; }
        if (!(diff <= bar)) failures++;
    }

    std::cout << "  [case " << index << "] " << core::dtype_name(c.dtype)
              << " [" << c.rows << ", " << c.cols << "]"
              << "  max_abs_err=" << worst;

    if (failures == 0) {
        std::cout << "  PASS" << std::endl;
        return true;
    }

    std::cout << "  FAIL (" << failures << "/" << got_bits.size()
              << " elements outside tolerance)" << std::endl;
    std::cout << "      worst at index " << worst_at
              << ": got " << bits_to_float(c.dtype, got_bits[worst_at])
              << ", want " << c.expected[worst_at] << std::endl;
    return false;
}

}

int main(int argc, char* argv[]) {
    std::string path = "tests/data/rmsnorm_ref.bin";
    if (argc > 1) path = argv[1];

    std::cout << "RMSNorm kernel vs NumPy reference" << std::endl;
    std::cout << "Reference: " << path << std::endl;

    try {
        auto cases = load_cases(path);
        int passed = 0;

        for (size_t i = 0; i < cases.size(); i++) {
            if (run_case(cases[i], static_cast<int>(i))) passed++;
        }

        std::cout << "\n" << passed << "/" << cases.size() << " cases passed" << std::endl;
        return (passed == static_cast<int>(cases.size())) ? 0 : 1;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
