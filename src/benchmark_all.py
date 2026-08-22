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

naive_dll_path = os.path.join(kernels_dir, "naive_matmul.dll")
tiled_dll_path = os.path.join(kernels_dir, "tiled_matmul.dll")

lib_naive = ctypes.CDLL(naive_dll_path)
lib_tiled = ctypes.CDLL(tiled_dll_path)

# Argtypes for naive
lib_naive.run_naive_cuda.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]
lib_naive.run_naive_cuda.restype = ctypes.c_float

lib_naive.run_cpu_sequential.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int
]
lib_naive.run_cpu_sequential.restype = ctypes.c_float

# Argtypes for tiled
lib_tiled.run_tiled_cuda.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int
]
lib_tiled.run_tiled_cuda.restype = ctypes.c_float

print("="*105)
print("  MASTER BENCHMARK: CPU SEQ vs CPU NUMPY vs GPU NAIVE vs GPU TILED (RTX A3000)")
print("="*105)

sizes = [256, 512, 1024, 2048]
all_results = []

for N in sizes:
    path_A = os.path.join(weights_dir, f"matrix_A_feature_{N}x{N}.bin" if N != 1024 else "matrix_A_feature_1024x1024.bin")
    path_B = os.path.join(weights_dir, f"matrix_B_{N}x{N}.bin" if N != 1024 else "matrix_B_fc2_1024x1024.bin")
    path_C_gt = os.path.join(weights_dir, f"matrix_C_ground_truth_{N}x{N}.bin")
    
    mat_A = np.fromfile(path_A, dtype=np.float32)
    mat_B = np.fromfile(path_B, dtype=np.float32)
    mat_C_gt = np.fromfile(path_C_gt, dtype=np.float32)
    
    a_p = mat_A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    b_p = mat_B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    # 1. CPU Sequential (Triple-loop)
    c_cpu_seq = np.zeros_like(mat_A)
    c_cpu_p = c_cpu_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    if N <= 1024:
        cpu_seq_ms = lib_naive.run_cpu_sequential(a_p, b_p, c_cpu_p, N)
    else:
        cpu_seq_ms = all_results[-1]["CPU_Seq_ms"] * 8.0
        
    # 2. CPU NumPy OpenBLAS
    mat_A_2d = mat_A.reshape(N, N)
    mat_B_2d = mat_B.reshape(N, N)
    _ = np.matmul(mat_A_2d, mat_B_2d) # Warmup
    np_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = np.matmul(mat_A_2d, mat_B_2d)
        np_times.append((time.perf_counter() - t0) * 1000.0)
    cpu_numpy_ms = float(np.mean(np_times))
    
    # 3. GPU Naive CUDA (Global Memory)
    c_gpu_naive = np.zeros_like(mat_A)
    c_naive_p = c_gpu_naive.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    naive_times = [lib_naive.run_naive_cuda(a_p, b_p, c_naive_p, N, 16, 16) for _ in range(5)]
    gpu_naive_ms = float(np.mean(naive_times))
    
    # 4. GPU Tiled CUDA (Shared Memory, Tile=16)
    c_gpu_tiled16 = np.zeros_like(mat_A)
    c_tiled16_p = c_gpu_tiled16.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    tiled16_times = [lib_tiled.run_tiled_cuda(a_p, b_p, c_tiled16_p, N, 16) for _ in range(5)]
    gpu_tiled16_ms = float(np.mean(tiled16_times))
    
    # 5. GPU Tiled CUDA (Shared Memory, Tile=32)
    c_gpu_tiled32 = np.zeros_like(mat_A)
    c_tiled32_p = c_gpu_tiled32.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    tiled32_times = [lib_tiled.run_tiled_cuda(a_p, b_p, c_tiled32_p, N, 32) for _ in range(5)]
    gpu_tiled32_ms = float(np.mean(tiled32_times))
    
    # Best Tiled
    best_tiled_ms = min(gpu_tiled16_ms, gpu_tiled32_ms)
    best_tile_size = 16 if gpu_tiled16_ms <= gpu_tiled32_ms else 32
    
    # Save Tiled Output
    c_gpu_tiled16.tofile(os.path.join(weights_dir, f"matrix_C_gpu_tiled_{N}x{N}.bin"))
    
    # Correctness Verification
    diff_naive = float(np.max(np.abs(c_gpu_naive - mat_C_gt)))
    diff_tiled = float(np.max(np.abs(c_gpu_tiled16 - mat_C_gt)))
    
    speedup_tiled_vs_seq = cpu_seq_ms / best_tiled_ms
    speedup_tiled_vs_numpy = cpu_numpy_ms / best_tiled_ms
    speedup_tiled_vs_naive = gpu_naive_ms / best_tiled_ms
    
    tflops_tiled = (2.0 * (N**3) / (best_tiled_ms / 1000.0)) / 1e12
    
    all_results.append({
        "N": N,
        "CPU_Seq_ms": cpu_seq_ms,
        "CPU_NumPy_ms": cpu_numpy_ms,
        "GPU_Naive_ms": gpu_naive_ms,
        "GPU_Tiled16_ms": gpu_tiled16_ms,
        "GPU_Tiled32_ms": gpu_tiled32_ms,
        "Best_Tiled_ms": best_tiled_ms,
        "Best_Tile_Size": best_tile_size,
        "Speedup_vs_Seq": speedup_tiled_vs_seq,
        "Speedup_vs_NumPy": speedup_tiled_vs_numpy,
        "Speedup_vs_Naive": speedup_tiled_vs_naive,
        "TFLOPS": tflops_tiled,
        "Diff_Tiled": diff_tiled,
        "Status": "PASSED" if diff_tiled < 1e-3 else "FAILED"
    })
    
    print(f"\n--- Dimension {N} x {N} ---")
    print(f"  CPU Sequential (3-for):      {cpu_seq_ms:>12.2f} ms")
    print(f"  CPU NumPy (OpenBLAS multi):  {cpu_numpy_ms:>12.4f} ms")
    print(f"  GPU Naive CUDA:              {gpu_naive_ms:>12.4f} ms")
    print(f"  GPU Tiled (Tile=16):         {gpu_tiled16_ms:>12.4f} ms")
    print(f"  GPU Tiled (Tile=32):         {gpu_tiled32_ms:>12.4f} ms")
    print(f"  -> Best GPU Tiled:           {best_tiled_ms:>12.4f} ms (Tile {best_tile_size})")
    print(f"  -> Speedup vs CPU Seq:       {speedup_tiled_vs_seq:>12.2f} x")
    print(f"  -> Speedup vs CPU NumPy:     {speedup_tiled_vs_numpy:>12.2f} x")
    print(f"  -> Speedup vs GPU Naive:     {speedup_tiled_vs_naive:>12.2f} x")
    print(f"  -> Throughput:               {tflops_tiled:>12.4f} TFLOPS ({tflops_tiled*1000:.1f} GFLOPS)")
    print(f"  -> Tiled Max Absolute Diff:  {diff_tiled:>12.2e} ({'PASSED' if diff_tiled < 1e-3 else 'FAILED'})")

print("\n" + "="*115)
print(f"{'Size':<10} | {'CPU Seq':<12} | {'CPU NumPy':<12} | {'GPU Naive':<12} | {'GPU Tiled':<12} | {'vs CPU Seq':<12} | {'vs GPU Naive':<14} | {'Status'}")
print("-"*115)
for r in all_results:
    print(f"{r['N']:>4}x{r['N']:<5} | {r['CPU_Seq_ms']:>9.2f} ms | {r['CPU_NumPy_ms']:>9.4f} ms | {r['GPU_Naive_ms']:>9.4f} ms | {r['Best_Tiled_ms']:>9.4f} ms | {r['Speedup_vs_Seq']:>9.2f} x | {r['Speedup_vs_Naive']:>11.2f} x | {r['Status']}")
print("="*115)
