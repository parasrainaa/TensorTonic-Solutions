#include <cuda_runtime.h>

__global__ void relu_kernel(const float* input, float* output, int N) {
    // Store N element-wise results in output; this kernel returns no value.
    int tx = threadIdx.x;
    float temp = 0.0f;
    output[blockDim.x*blockIdx.x + tx] = fmaxf(0,input[blockDim.x*blockIdx.x+tx]);
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
// now what's the way to make it faster? we can 