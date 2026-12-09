#include <cuda_runtime.h>
#define WARP 32
__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int N) {
    // Write code here
    int gtid  = blockIdx.x*blockDim.x + threadIdx.x;
    int row = gtid/32;
    float sum = 0.0f;
    int lane = gtid % 32;
     if (row >= M) return;
    for(int col = lane; col < N;col+=32){
        sum += A[row*N + col]*x[col];
    }

     for (int offset = WARP / 2; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    if(lane == 0){
        y[row] = sum;
    }
}

extern "C" void solve(const float* A, const float* x, float* y, int M, int N) {
    dim3 threads(256);
    dim3 blocks((M + 7) / 8);
    gemv_kernel<<<blocks, threads>>>(A, x, y, M, N);
    cudaDeviceSynchronize();
}
