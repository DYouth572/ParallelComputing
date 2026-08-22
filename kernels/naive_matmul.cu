#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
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
//  CPU SEQUENTIAL MATRIX MULTIPLICATION (Triple-loop, O(N^3))
//  This is the "baseline" sequential version required by the project spec.
// ============================================================================
void cpu_matmul_sequential(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

/**
 * DLL-exported CPU sequential matmul for Python ctypes.
 * Returns execution time in milliseconds.
 */
extern "C" __declspec(dllexport) float run_cpu_sequential(
    const float* h_A,
    const float* h_B,
    float* h_C,
    int N) {
    clock_t t0 = clock();
    cpu_matmul_sequential(h_A, h_B, h_C, N);
    clock_t t1 = clock();
    return (float)(t1 - t0) * 1000.0f / (float)CLOCKS_PER_SEC;
}

// ============================================================================
//  NAIVE CUDA KERNEL: Each thread computes one element C[row][col]
// ============================================================================

/**
 * Naive Matrix Multiplication CUDA Kernel: C = A * B
 * Matrix Dimensions: A (N x N), B (N x N), C (N x N) - Row-Major Order
 * Each thread computes one element C[row][col] via Global Memory access.
 */
__global__ void matmulNaiveKernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

/**
 * C-Interface exported function for Python ctypes integration.
 * Runs Naive CUDA Kernel on host buffers A, B and writes to C.
 * Returns kernel execution time in milliseconds.
 */
extern "C" __declspec(dllexport) float run_naive_cuda(
    const float* h_A,
    const float* h_B,
    float* h_C,
    int N,
    int block_dim_x,
    int block_dim_y) {

    size_t bytes = (size_t)N * N * sizeof(float);
    float *d_A = NULL, *d_B = NULL, *d_C = NULL;

    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(block_dim_x, block_dim_y);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up run
    matmulNaiveKernel<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed run
    CUDA_CHECK(cudaEventRecord(start, 0));
    matmulNaiveKernel<<<grid, block>>>(d_A, d_B, d_C, N);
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

// Helper to read raw binary float32 file
int load_bin_file(const char* filepath, float* buffer, size_t count) {
    FILE* fp = fopen(filepath, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Cannot open file for reading: %s\n", filepath);
        return 0;
    }
    size_t read_items = fread(buffer, sizeof(float), count, fp);
    fclose(fp);
    if (read_items != count) {
        fprintf(stderr, "[ERROR] Expected %zu floats, but read %zu from %s\n", count, read_items, filepath);
        return 0;
    }
    return 1;
}

// Helper to write raw binary float32 file
int save_bin_file(const char* filepath, const float* buffer, size_t count) {
    FILE* fp = fopen(filepath, "wb");
    if (!fp) {
        fprintf(stderr, "[ERROR] Cannot open file for writing: %s\n", filepath);
        return 0;
    }
    size_t written = fwrite(buffer, sizeof(float), count, fp);
    fclose(fp);
    return written == count;
}

// Standalone CLI Executable
int main(int argc, char** argv) {
    printf("======================================================================\n");
    printf("  PARALLEL COMPUTING: CPU SEQUENTIAL + NAIVE CUDA (PHASE 2)\n");
    printf("======================================================================\n");

    int N = 1024;
    int block_size = 16;
    char path_A[512] = "../weights/matrix_A_feature_1024x1024.bin";
    char path_B[512] = "../weights/matrix_B_fc2_1024x1024.bin";
    char path_C_out[512] = "../weights/matrix_C_gpu_naive_1024x1024.bin";
    char path_C_gt[512] = "../weights/matrix_C_ground_truth_1024x1024.bin";

    if (argc >= 2) N = atoi(argv[1]);
    if (argc >= 3) snprintf(path_A, sizeof(path_A), "%s", argv[2]);
    if (argc >= 4) snprintf(path_B, sizeof(path_B), "%s", argv[3]);
    if (argc >= 5) snprintf(path_C_out, sizeof(path_C_out), "%s", argv[4]);
    if (argc >= 6) snprintf(path_C_gt, sizeof(path_C_gt), "%s", argv[5]);
    if (argc >= 7) block_size = atoi(argv[6]);

    printf("[CONFIG] Matrix Dimension:    %d x %d\n", N, N);
    printf("[CONFIG] Block Configuration: (%d, %d) -> %d Threads/Block\n", 
           block_size, block_size, block_size * block_size);
    printf("[CONFIG] Grid Configuration:  (%d, %d) Blocks\n", 
           (N + block_size - 1) / block_size, (N + block_size - 1) / block_size);
    printf("[CONFIG] Input A (Feature):   %s\n", path_A);
    printf("[CONFIG] Input B (Weights):   %s\n", path_B);
    printf("[CONFIG] Output C (GPU):      %s\n", path_C_out);
    printf("[CONFIG] Ground Truth C:      %s\n", path_C_gt);

    // Query GPU info
    int device_id = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    printf("\n[HARDWARE] GPU Device:        %s (Compute %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("[HARDWARE] Global Memory:     %.2f GB\n", (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("[HARDWARE] Memory Bus Width:  %d bits\n", prop.memoryBusWidth);
    printf("[HARDWARE] Max Shared Mem/Block: %zu KB\n", prop.sharedMemPerBlock / 1024);

    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);

    float* h_A = (float*)malloc(bytes);
    float* h_B = (float*)malloc(bytes);
    float* h_C = (float*)malloc(bytes);
    float* h_C_gt = (float*)malloc(bytes);

    if (!h_A || !h_B || !h_C || !h_C_gt) {
        fprintf(stderr, "[ERROR] Host memory allocation failed for %zu bytes!\n", bytes);
        return EXIT_FAILURE;
    }

    // Load matrices
    printf("\n[1/4] Loading input binary matrices from disk...\n");
    if (!load_bin_file(path_A, h_A, count)) return EXIT_FAILURE;
    if (!load_bin_file(path_B, h_B, count)) return EXIT_FAILURE;
    int has_gt = load_bin_file(path_C_gt, h_C_gt, count);

    // Device Memory Allocation
    printf("[2/4] Allocating GPU VRAM (%.2f MB total) & Copying Host -> Device...\n", 
           (bytes * 3) / (1024.0 * 1024.0));
    float *d_A = NULL, *d_B = NULL, *d_C = NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(block_size, block_size);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ---- CPU SEQUENTIAL BENCHMARK ----
    printf("[3/6] Running CPU Sequential Triple-Loop Matmul (single-threaded)...\n");
    float* h_C_cpu = (float*)malloc(bytes);
    double cpu_seq_total_ms = 0.0;
    int cpu_runs = (N <= 512) ? 3 : 1;  // Only 1 run for large matrices (slow)
    for (int r = 0; r < cpu_runs; ++r) {
        clock_t t0 = clock();
        cpu_matmul_sequential(h_A, h_B, h_C_cpu, N);
        clock_t t1 = clock();
        cpu_seq_total_ms += (double)(t1 - t0) * 1000.0 / (double)CLOCKS_PER_SEC;
    }
    double cpu_seq_avg_ms = cpu_seq_total_ms / cpu_runs;
    printf("  -> CPU Sequential Time: %.4f ms (avg of %d run%s)\n", 
           cpu_seq_avg_ms, cpu_runs, cpu_runs > 1 ? "s" : "");

    // Verify CPU sequential vs Ground Truth
    if (has_gt) {
        float cpu_max_diff = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            float diff = fabsf(h_C_cpu[i] - h_C_gt[i]);
            if (diff > cpu_max_diff) cpu_max_diff = diff;
        }
        printf("  -> CPU Sequential vs Ground Truth Max Error: %.6e (%s)\n", 
               cpu_max_diff, cpu_max_diff < 1e-3f ? "PASSED" : "FAILED");
    }

    // ---- GPU NAIVE BENCHMARK ----
    printf("[4/6] Warming up & Executing Naive CUDA Kernel...\n");
    matmulNaiveKernel<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5 Iterations Benchmark
    int num_runs = 5;
    float total_ms = 0.0f;
    for (int r = 0; r < num_runs; ++r) {
        CUDA_CHECK(cudaEventRecord(start, 0));
        matmulNaiveKernel<<<grid, block>>>(d_A, d_B, d_C, N);
        CUDA_CHECK_KERNEL();
        CUDA_CHECK(cudaEventRecord(stop, 0));
        CUDA_CHECK(cudaEventSynchronize(stop));
        
        float run_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&run_ms, start, stop));
        total_ms += run_ms;
    }
    float avg_ms = total_ms / num_runs;

    // Copy result back
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    save_bin_file(path_C_out, h_C, count);

    // Metrics computation
    // Total FLOPs for NxN matmul = 2 * N^3
    double total_flops = 2.0 * (double)N * (double)N * (double)N;
    double gflops = (total_flops / (avg_ms / 1000.0)) / 1e9;
    
    // Total Global Memory Accesses in Naive Kernel:
    // Each thread reads N floats from A and N floats from B, and writes 1 float to C
    // Total Bytes = N^2 * (2*N + 1) * sizeof(float)
    double mem_bytes = (double)N * (double)N * (2.0 * (double)N + 1.0) * sizeof(float);
    double effective_bandwidth_gbps = (mem_bytes / (avg_ms / 1000.0)) / 1e9;

    double speedup_vs_cpu_seq = cpu_seq_avg_ms / avg_ms;

    printf("\n======================================================================\n");
    printf("  PERFORMANCE BENCHMARK RESULTS (Average of %d runs)\n", num_runs);
    printf("======================================================================\n");
    printf("  -> CPU Sequential Time:      %.4f ms\n", cpu_seq_avg_ms);
    printf("  -> GPU Naive Kernel Time:    %.4f ms (%.6f s)\n", avg_ms, avg_ms / 1000.0);
    printf("  -> Speedup (GPU/CPU Seq):    %.2f x\n", speedup_vs_cpu_seq);
    printf("  -> Computational Throughput:  %.2f GFLOPS (%.4f TFLOPS)\n", gflops, gflops / 1000.0);
    printf("  -> Naive Memory Demand:      %.2f GB/s\n", effective_bandwidth_gbps);

    // Correctness Verification
    printf("\n[5/6] Numerical Correctness Verification against CPU Ground Truth...\n");
    if (has_gt) {
        float max_abs_diff = 0.0f;
        float total_abs_diff = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            float diff = fabsf(h_C[i] - h_C_gt[i]);
            if (diff > max_abs_diff) {
                max_abs_diff = diff;
            }
            total_abs_diff += diff;
        }
        float mean_abs_diff = total_abs_diff / (float)count;
        printf("  -> Max Absolute Difference:  %.6e\n", max_abs_diff);
        printf("  -> Mean Absolute Difference: %.6e\n", mean_abs_diff);
        
        if (max_abs_diff < 1e-3f) {
            printf("  -> VERIFICATION STATUS:       >>> PASSED (100%% Numerical Accuracy) <<<\n");
        } else {
            printf("  -> VERIFICATION STATUS:       >>> FAILED (Difference exceeds tolerance) <<<\n");
        }
    } else {
        printf("  [WARNING] Ground Truth file not found at %s. Skipping comparison.\n", path_C_gt);
    }
    printf("======================================================================\n");

    // Summary Table
    printf("\n[6/6] SUMMARY TABLE:\n");
    printf("----------------------------------------------------------------------\n");
    printf("  %-28s : %12.4f ms\n", "CPU Sequential (triple-loop)", cpu_seq_avg_ms);
    printf("  %-28s : %12.4f ms\n", "GPU Naive CUDA", avg_ms);
    printf("  %-28s : %12.2f x\n", "Speedup (GPU Naive/CPU Seq)", speedup_vs_cpu_seq);
    printf("----------------------------------------------------------------------\n\n");

    // Clean up
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_cpu);
    free(h_C_gt);

    return EXIT_SUCCESS;
}
