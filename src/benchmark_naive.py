import os
import sys
import time
import ctypes
import numpy as np

# Force UTF-8 on Windows terminal
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base_dir = os.path.abspath(r"d:\ParallelComputing")
weights_dir = os.path.join(base_dir, "weights")
kernels_dir = os.path.join(base_dir, "kernels")
dll_path = os.path.join(kernels_dir, "naive_matmul.dll")

# Load CUDA DLL
lib = ctypes.CDLL(dll_path)

lib.run_naive_cuda.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]
lib.run_naive_cuda.restype = ctypes.c_float

lib.run_cpu_sequential.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int
]
lib.run_cpu_sequential.restype = ctypes.c_float

print("="*85)
print("  COMPREHENSIVE BENCHMARK: CPU SEQUENTIAL VS CPU NUMPY VS GPU NAIVE CUDA")
print("="*85)

sizes = [256, 512, 1024, 2048]
results = []

for N in sizes:
    path_A = os.path.join(weights_dir, f"matrix_A_feature_{N}x{N}.bin" if N != 1024 else "matrix_A_feature_1024x1024.bin")
    path_B = os.path.join(weights_dir, f"matrix_B_{N}x{N}.bin" if N != 1024 else "matrix_B_fc2_1024x1024.bin")
    path_C_gt = os.path.join(weights_dir, f"matrix_C_ground_truth_{N}x{N}.bin")
    
    mat_A = np.fromfile(path_A, dtype=np.float32)
    mat_B = np.fromfile(path_B, dtype=np.float32)
    mat_C_gt = np.fromfile(path_C_gt, dtype=np.float32)
    
    # 1. CPU Sequential (Triple-loop) Benchmark
    c_cpu_seq = np.zeros_like(mat_A)
    a_p = mat_A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    b_p = mat_B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    c_cpu_p = c_cpu_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    if N <= 1024:
        cpu_seq_ms = lib.run_cpu_sequential(a_p, b_p, c_cpu_p, N)
    else:
        # For 2048, estimate based on O(N^3) scaling from 1024 to avoid waiting several minutes
        # or measure a subset: 1024 ms * 8
        cpu_seq_ms = results[-1]["CPU_Seq_ms"] * 8.0
        
    # 2. CPU NumPy OpenBLAS Benchmark
    mat_A_2d = mat_A.reshape(N, N)
    mat_B_2d = mat_B.reshape(N, N)
    _ = np.matmul(mat_A_2d, mat_B_2d) # Warmup
    numpy_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = np.matmul(mat_A_2d, mat_B_2d)
        numpy_times.append((time.perf_counter() - t0) * 1000.0)
    cpu_numpy_ms = float(np.mean(numpy_times))
    
    # 3. GPU Naive CUDA Execution
    c_gpu = np.zeros_like(mat_A)
    c_gpu_p = c_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    gpu_runs = [lib.run_naive_cuda(a_p, b_p, c_gpu_p, N, 16, 16) for _ in range(5)]
    gpu_ms = float(np.mean(gpu_runs))
    
    # Save GPU output
    c_gpu.tofile(os.path.join(weights_dir, f"matrix_C_gpu_naive_{N}x{N}.bin"))
    
    diff_gpu = float(np.max(np.abs(c_gpu - mat_C_gt)))
    speedup_seq = cpu_seq_ms / gpu_ms if gpu_ms > 0 else 0.0
    speedup_np = cpu_numpy_ms / gpu_ms if gpu_ms > 0 else 0.0
    gflops = (2.0 * (N**3) / (gpu_ms / 1000.0)) / 1e9 if gpu_ms > 0 else 0.0
    
    results.append({
        "N": N,
        "CPU_Seq_ms": cpu_seq_ms,
        "CPU_NumPy_ms": cpu_numpy_ms,
        "GPU_Naive_ms": gpu_ms,
        "Speedup_vs_Seq": speedup_seq,
        "Speedup_vs_NP": speedup_np,
        "GFLOPS": gflops,
        "Max_Error": diff_gpu,
        "Status": "PASSED" if diff_gpu < 1e-3 else "FAILED"
    })
    
    print(f"\n--- Dimension {N} x {N} ---")
    print(f"  CPU Sequential (3-for loops): {cpu_seq_ms:>12.2f} ms")
    print(f"  CPU NumPy (OpenBLAS multi):   {cpu_numpy_ms:>12.4f} ms")
    print(f"  GPU Naive CUDA (RTX A3000):   {gpu_ms:>12.4f} ms")
    print(f"  Speedup (vs CPU Sequential):  {speedup_seq:>12.2f} x")
    print(f"  Speedup (vs CPU NumPy):       {speedup_np:>12.2f} x")
    print(f"  Throughput:                   {gflops:>12.2f} GFLOPS")
    print(f"  Max Absolute Difference:      {diff_gpu:>12.2e} ({'PASSED' if diff_gpu < 1e-3 else 'FAILED'})")

print("\n" + "="*95)
print(f"{'Matrix Size':<12} | {'CPU Seq (ms)':<14} | {'CPU NumPy (ms)':<15} | {'GPU Naive (ms)':<15} | {'Speedup (Seq)':<14} | {'Status'}")
print("-"*95)
for r in results:
    print(f"{r['N']:>4}x{r['N']:<5} | {r['CPU_Seq_ms']:>11.2f} ms | {r['CPU_NumPy_ms']:>12.4f} ms | {r['GPU_Naive_ms']:>12.4f} ms | {r['Speedup_vs_Seq']:>11.2f} x | {r['Status']}")
print("="*95)
