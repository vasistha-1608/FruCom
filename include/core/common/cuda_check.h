#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace core {

    // Throws on a failed CUDA API call. Use for everything that returns cudaError_t.
    inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
        if (err != cudaSuccess) {
            throw std::runtime_error(
                std::string("CUDA error: ") + cudaGetErrorString(err) +
                "\n  at " + file + ":" + std::to_string(line) +
                "\n  in " + expr);
        }
    }

    // Kernel launches report failures out-of-band, so they need their own check:
    // cudaGetLastError() catches launch-configuration errors, and the sync catches
    // faults raised during execution. Without this, a bad kernel fails silently.
    inline void cuda_check_kernel(const char* name, const char* file, int line) {
        cuda_check(cudaGetLastError(), name, file, line);
        cuda_check(cudaDeviceSynchronize(), name, file, line);
    }

}

#define CUDA_CHECK(expr) ::core::cuda_check((expr), #expr, __FILE__, __LINE__)

// Call immediately after a <<<>>> launch. Synchronizes, so keep it out of hot
// loops once kernels are on the critical path.
#define CUDA_CHECK_KERNEL(name) ::core::cuda_check_kernel((name), __FILE__, __LINE__)
