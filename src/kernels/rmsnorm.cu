#include "core/common/cuda_check.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

    // Both half types need the same two operations; everything else is shared.
    template <typename T> struct Cvt;

    template <> struct Cvt<half> {
        static __device__ __forceinline__ float to_f32(half v) { return __half2float(v); }
        static __device__ __forceinline__ half from_f32(float v) { return __float2half(v); }
    };

    template <> struct Cvt<__nv_bfloat16> {
        static __device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
        static __device__ __forceinline__ __nv_bfloat16 from_f32(float v) { return __float2bfloat16(v); }
    };

    // One block per token row.
    //
    // TODO(perf): this is still one thread per row -- a parallel reduction over
    // the row is the next optimization. The accompanying test in tests/ pins the
    // numerics so that rewrite can be verified rather than hoped at.
    template <typename T>
    __global__ void rms_norm_kernel(
        T* output,
        const T* input,
        const T* weight,
        int hidden_dim,
        int num_tokens,
        float epsilon
    ) {
        int row = blockIdx.x;
        if (row >= num_tokens) return;

        const T* row_input = input + static_cast<size_t>(row) * hidden_dim;
        T* row_output = output + static_cast<size_t>(row) * hidden_dim;

        if (threadIdx.x == 0) {
            // Accumulate in fp32: a bf16 accumulator would saturate its 7-bit
            // mantissa long before the end of a 3072-wide row.
            float sum_sq = 0.0f;
            for (int i = 0; i < hidden_dim; i++) {
                float val = Cvt<T>::to_f32(row_input[i]);
                sum_sq += val * val;
            }

            float rms = rsqrtf((sum_sq / hidden_dim) + epsilon);

            for (int i = 0; i < hidden_dim; i++) {
                float val = Cvt<T>::to_f32(row_input[i]);
                float w   = Cvt<T>::to_f32(weight[i]);
                row_output[i] = Cvt<T>::from_f32(val * rms * w);
            }
        }
    }

    template <typename T>
    void launch(void* out, const void* in, const void* w, int rows, int cols, float eps) {
        dim3 grid(rows);
        dim3 block(1);

        rms_norm_kernel<T><<<grid, block>>>(
            static_cast<T*>(out),
            static_cast<const T*>(in),
            static_cast<const T*>(w),
            cols,
            rows,
            eps
        );
        CUDA_CHECK_KERNEL("rms_norm_kernel");
    }

}

extern "C" {

    void launch_rms_norm_fp16(void* out, const void* in, const void* w, int rows, int cols, float eps) {
        launch<half>(out, in, w, rows, cols, eps);
    }

    void launch_rms_norm_bf16(void* out, const void* in, const void* w, int rows, int cols, float eps) {
        launch<__nv_bfloat16>(out, in, w, rows, cols, eps);
    }

}
