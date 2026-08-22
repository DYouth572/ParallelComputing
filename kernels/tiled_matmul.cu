#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "[CUDA ERROR] %s (code %d) at line %d in %s\n",    \
                    cudaGetErrorString(err), (int)err, __LINE__, __FILE__);    \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

#define CUDA_CHECK_KERNEL()                                                    \
    do {                                                                       \
        cudaError_t err = cudaGetLastError();                                  \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "[CUDA KERNEL LAUNCH ERROR] %s (code %d) at line %d in %s\n", \
                    cudaGetErrorString(err), (int)err, __LINE__, __FILE__);    \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ============================================================================
//  PHASE 3: TILED MATRIX MULTIPLICATION KERNEL WITH SHARED MEMORY
// ============================================================================

/**
 * Tiled Matrix Multiplication CUDA Kernel: C = A * B
 * Utilizes On-Chip Shared Memory (__shared__) to cache sub-matrix tiles,
 * reducing Global Memory bandwidth traffic by a factor of TILE_WIDTH.
 * 
 * Thread Synchronization: __syncthreads() guarantees all threads in block
 * complete loading into shared memory before arithmetic operations begin.
 */
template <int TILE_WIDTH>
__global__ void matmulTiledKernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int N) {
    // 2D Static Shared Memory Allocation on-chip
    __shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_WIDTH + ty;
    int col = blockIdx.x * TILE_WIDTH + tx;

    float sum = 0.0f;
    int num_tiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    // Loop over sub-matrix tiles along the K dimension
    for (int p = 0; p < num_tiles; ++p) {
        // 1. Collaborative Loading: Global Memory -> Shared Memory
        int col_A = p * TILE_WIDTH + tx;
        int row_B = p * TILE_WIDTH + ty;

        // Boundary Check for Matrix A
        if (row < N && col_A < N) {
            s_A[ty][tx] = A[row * N + col_A];
        } else {
            s_A[ty][tx] = 0.0f;
        }

        // Boundary Check for Matrix B
        if (row_B < N && col < N) {
            s_B[ty][tx] = B[row_B * N + col];
        } else {
            s_B[ty][tx] = 0.0f;
        }

        // 2. Barrier Synchronization: Ensure all threads loaded their data into shared memory
        __syncthreads();

        // 3. Compute Partial Dot Product from fast Shared Memory
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += s_A[ty][k] * s_B[k][tx];
        }

        // 4. Barrier Synchronization: Ensure computation finished before next tile loads
        __syncthreads();
    }

    // Write final accumulated result to Global Memory
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

/**
 * C-Interface exported function for Python ctypes integration.
 * Runs Tiled CUDA Kernel (TILE_SIZE 16 or 32) and returns kernel execution time in ms.
 */
extern "C" __declspec(dllexport) float run_tiled_cuda(
    const float* h_A,
    const float* h_B,
    float* h_C,
    int N,
    int tile_size) {

    size_t bytes = (size_t)N * N * sizeof(float);
    float *d_A = NULL, *d_B = NULL, *d_C = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(tile_size, tile_size);
    dim3 grid((N + tile_size - 1) / tile_size, (N + tile_size - 1) / tile_size);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up run
    if (tile_size == 32) {
        matmulTiledKernel<32><<<grid, block>>>(d_A, d_B, d_C, N);
    } else {
        matmulTiledKernel<16><<<grid, block>>>(d_A, d_B, d_C, N);
    }
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    CUDA_CHECK(cudaEventRecord(start, 0));
    if (tile_size == 32) {
        matmulTiledKernel<32><<<grid, block>>>(d_A, d_B, d_C, N);
    } else {
        matmulTiledKernel<16><<<grid, block>>>(d_A, d_B, d_C, N);
    }
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return elapsed_ms;
}
