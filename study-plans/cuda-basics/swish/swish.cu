#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float fast_swish(float x) {
    return x * __fdividef(1.0f, 1.0f + __expf(-x));
}

__global__ void swish_kernel(const float* __restrict__ input,
                             float* __restrict__ output,
                             int N) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int idx = tid * 4;

    if (idx + 3 < N) {
        // 128-bit vectorized load
        float4 v = reinterpret_cast<const float4*>(input)[tid];
        v.x = fast_swish(v.x);
        v.y = fast_swish(v.y);
        v.z = fast_swish(v.z);
        v.w = fast_swish(v.w);
        // 128-bit vectorized store
        reinterpret_cast<float4*>(output)[tid] = v;
    } else if (idx < N) {
        // Handle remaining 1-3 tail elements
        for (int i = idx; i < N; ++i) {
            output[i] = fast_swish(input[i]);
        }
    }
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    swish_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
