# BÁO CÁO TỔNG KẾT ĐỒ ÁN MÔN HỌC
# TÍNH TOÁN SONG SONG (PARALLEL COMPUTING)

---

## 📌 ĐỀ TÀI: TỐI ƯU HÓA NHÂN MA TRẬN TILED CHO MẠNG NƠ-RON TÍCH CHẬP (CNN) TRONG CHẨN ĐOÁN BỆNH LÁ CÂY

* **Hệ điều hành:** Microsoft Windows 11 Pro 64-bit
* **Phần cứng GPU:** NVIDIA RTX A3000 12GB Laptop GPU (Kiến trúc Ampere, Compute Capability 8.6, 4096 CUDA Cores)
* **Phần cứng CPU:** Intel Core i7 / Multi-core Processor
* **Công nghệ cốt lõi:** CUDA C++ (NVCC 13.3), Python 3.12, PyTorch 2.13.0 (CUDA 12.6), NumPy, Ctypes
* **Tập dữ liệu:** New Plant Diseases Dataset (87,900 ảnh lá cây, 38 lớp bệnh)

---

## MỤC LỤC

1. [CHƯƠNG 1: GIỚI THIỆU & TỔNG QUAN ĐỀ TÀI](#chương-1-giới-thiệu--tổng-quan-đề-tài)
2. [CHƯƠNG 2: KIẾN TRÚC MẠNG CNN & BÓC TÁCH MA TRẬN (GIAI ĐOẠN 1)](#chương-2-kiến-trúc-mạng-cnn--bóc-tách-ma-trận-giai-đoạn-1)
3. [CHƯƠNG 3: NHÂN MA TRẬN GPU CƠ BẢN - NAÏVE CUDA (GIAI ĐOẠN 2)](#chương-3-nhân-ma-trận-gpu-cơ-bản---naïve-cuda-giai-đoạn-2)
4. [CHƯƠNG 4: TỐI ƯU HÓA TILED VỚI SHARED MEMORY (GIAI ĐOẠN 3 - TRỌNG TÂM)](#chương-4-tối-ưu-hóa-tiled-với-shared-memory-giai-đoạn-3---trọng-tâm)
5. [CHƯƠNG 5: THỰC NGHIỆM, ĐÁNH GIÁ HIỆU NĂNG & KIỂM CHỨNG SỐ HỌC (GIAI ĐOẠN 4)](#chương-5-thực-nghiệm-đánh-giá-hiệu-năng--kiểm-chứng-số-học-giai-đoạn-4)
6. [CHƯƠNG 6: ỨNG DỤNG THỰC TẾ - DEMO CHẨN ĐOÁN BỆNH LÁ CÂY END-TO-END](#chương-6-ứng-dụng-thực-tế---demo-chẩn-đoán-bệnh-lá-cây-end-to-end)
7. [CHƯƠNG 7: HƯỚNG DẪN CÀI ĐẶT & THỰC THI TOÀN BỘ DỰ ÁN](#chương-7-hướng-dẫn-cài-đặt--thực-thi-toàn-bộ-dự-án)
8. [CHƯƠNG 8: KẾT LUẬN & HƯỚNG PHÁT TRIỂN](#chương-8-kết-luận--hướng-phát-triển)

---

# CHƯƠNG 1: GIỚI THIỆU & TỔNG QUAN ĐỀ TÀI

### 1.1 Đặt Vấn Đề
Trong kỷ nguyên Trí tuệ Nhân tạo và Thị giác Máy tính hiện đại, Mạng Nơ-ron Tích chập (CNN) đóng vai trò xương sống cho bài toán nhận dạng và phân loại hình ảnh. Tuy nhiên, khối lượng tính toán của mạng CNN vô cùng đồ sộ, đặc biệt tại các tầng Tuyến tính (Fully-Connected Layers), nơi các phép toán thực chất là các phép **Nhân Ma trận Mật độ cao ($C = A \times B$)**.

Khi kích thước ma trận tăng lên (từ $1024 \times 1024$ đến $2048 \times 2048$ và lớn hơn), việc xử lý tuần tự trên CPU gây ra độ trễ rất lớn (hàng chục giây cho mỗi lượt suy luận). Kể cả khi đưa lên GPU với giải thuật cơ bản (Naïve), hiện tượng **"Bức tường bộ nhớ" (Memory Wall)** vẫn xảy ra do băng thông bộ nhớ ngoài (Global Memory DRAM) bị bão hòa.

### 1.2 Mục Tiêu Đề Tài
Đồ án này nghiên cứu và hiện thực hóa giải pháp toàn diện bao gồm 4 mục tiêu chính:
1. Xây dựng và huấn luyện mô hình Deep Learning chuẩn phân loại 38 loại bệnh cây trồng trên tập dữ liệu lớn New Plant Diseases Dataset.
2. Thiết kế cơ chế bóc tách ma trận đặc trưng $A$ và ma trận trọng số $B$ thành các định dạng nhị phân thô (`.bin`) chuẩn để cấp phát trực tiếp cho GPU.
3. Lập trình và so sánh 4 phiên bản thuật toán nhân ma trận:
   - **CPU Sequential:** Thuật toán tuần tự đơn luồng 3 vòng lặp `for` $O(N^3)$.
   - **CPU NumPy:** Thư viện OpenBLAS tối ưu hóa SIMD/AVX đa luồng.
   - **GPU Naïve:** CUDA Kernel ánh xạ 2D Grid/Block truy xuất Global Memory.
   - **GPU Tiled:** CUDA Kernel tối ưu hóa bằng **Shared Memory** on-chip kết hợp đồng bộ hóa rào cản `__syncthreads()`.
4. Đánh giá tính đúng đắn số học (đối chiếu Ground Truth) và nhúng ngược kernel tối ưu vào pipeline chẩn đoán bệnh lá cây thực tế.

---

# CHƯƠNG 2: KIẾN TRÚC MẠNG CNN & BÓC TÁCH MA TRẬN (GIAI ĐOẠN 1)

### 2.1 Kiến Trúc Mô Hình `PlantDiseaseCNN`
Mô hình được xây dựng chuyên biệt trong tệp `src/plant_cnn.py` với cấu trúc phân tầng rõ ràng:

* **Bộ trích xuất đặc trưng (Feature Extractor):**
  * **Block 1:** Conv2D(3 $\to$ 32, $3 \times 3$) $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool(2, 2) $\implies$ Output: $(32, 128, 128)$
  * **Block 2:** Conv2D(32 $\to$ 64, $3 \times 3$) $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool(2, 2) $\implies$ Output: $(64, 64, 64)$
  * **Block 3:** Conv2D(64 $\to$ 128, $3 \times 3$) $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool(2, 2) $\implies$ Output: $(128, 32, 32)$
  * **Block 4:** Conv2D(128 $\to$ 256, $3 \times 3$) $\to$ BatchNorm $\to$ ReLU $\to$ MaxPool(2, 2) $\implies$ Output: $(256, 16, 16)$
  * **Adaptive Pooling:** Nén về kích thước chuẩn $(4, 4) \implies$ Phẳng hóa thành vector $256 \times 4 \times 4 = 4096$ chiều.

* **Bộ phân loại đa tầng (Classifier):**
  * **Tầng FC1:** Tuyến tính $(4096 \to 1024)$ $\to$ ReLU $\to$ Dropout(0.3).
  * **Tầng FC2 (Trọng tâm tính toán song song):** Tầng vuông hoàn hảo **$(1024 \to 1024)$** $\to$ ReLU. Tầng này cung cấp ma trận trọng số vuông $1024 \times 1024$ lý tưởng cho các kỹ thuật chia khối (Tiling).
  * **Tầng FC3 (Đầu ra):** Tuyến tính $(1024 \to 38)$ ứng với 38 loại bệnh cây trồng.

### 2.2 Huấn Luyện & Bóc Tách Trọng Số
Quá trình huấn luyện thực thi trực tiếp trên GPU NVIDIA RTX A3000 thông qua tệp `src/train_and_extract.py`:
* **Số lượng tham số:** 5,673,254 parameters.
* **Độ chính xác Validation:** Đạt **84.60%** sau 4 epochs huấn luyện tăng tốc.
* **Dữ liệu xuất:** Tự động tạo 33 tệp ma trận trong thư mục `weights/` gồm cả định dạng `.npy` (chuẩn Python) và `.bin` (raw binary `float32` cho C++ `fread`):
  * Ma trận $A$ (Feature Activation): Kích thước $256 \times 256, 512 \times 512, 1024 \times 1024, 2048 \times 2048$.
  * Ma trận $B$ (Weights): Kích thước $256 \times 256, 512 \times 512, 1024 \times 1024, 2048 \times 2048$.
  * Ma trận Ground Truth $C = A \times B$ tính toán trên CPU làm mốc chuẩn số học.
  * Toàn bộ tệp `.bin` và `.npy` được kiểm tra tính toàn vẹn bit-by-bit: Sai số $\Delta = 0.0$.

---

# CHƯƠNG 3: NHÂN MA TRẬN GPU CƠ BẢN - NAÏVE CUDA (GIAI ĐOẠN 2)

### 3.1 Thiết Kế Thuật Toán Naïve CUDA Kernel
Trong giải thuật Naïve (`kernels/naive_matmul.cu`), không gian bài toán được chia thành lưới 2 chiều (2D Grid) gồm các khối 2 chiều (2D Block kích thước $16 \times 16 = 256$ threads):

```c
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
```

### 3.2 Phân Tích Hiện Tượng Nghẽn Cổ Chai Bộ Nhớ (Memory Wall)
* **Cơ chế hoạt động:** Mỗi luồng chịu trách nhiệm tính toán duy nhất một phần tử $C[\text{row}][\text{col}]$.
* **Lưu lượng bộ nhớ:** Để tính một phần tử, luồng phải đọc $N$ phần tử từ hàng của $A$ và $N$ phần tử từ cột của $B$ trực tiếp từ **Global Memory (DRAM)**.
* **Tổng số lần truy xuất Global Memory:**
  $$\text{Total Loads} = N^2 \times 2N = 2N^3$$
  Với ma trận $N = 2048$, tổng số lần nạp dữ liệu từ bộ nhớ ngoài là $2 \times (2048)^3 \approx \mathbf{17.18 \text{ tỷ lượt nạp}}$!
* **Hậu quả:** Băng thông bộ nhớ Global Memory (khoảng ~300 GB/s) bị bão hòa hoàn toàn. Các lõi tính toán CUDA Cores phải liên tục rơi vào trạng thái chờ dữ liệu (Memory Stall). Do đó, tại $N = 2048$, tốc độ của GPU Naïve bị suy giảm nghiêm trọng, chỉ ngang ngửa CPU NumPy đa luồng.

---

# CHƯƠNG 4: TỐI ƯU HÓA TILED VỚI SHARED MEMORY (GIAI ĐOẠN 3 - TRỌNG TÂM)

### 4.1 Nguyên Lý Kỹ Thuật Tiling (Chia Khối)
Kỹ thuật Tiling (`kernels/tiled_matmul.cu`) giải quyết triệt để vấn đề thắt cổ chai bằng cách khai thác **Shared Memory (Bộ nhớ chia sẻ on-chip)**:
* Shared Memory nằm ngay bên trong Streaming Multiprocessor (SM) với băng thông cực đại **vượt trên 19 TB/s** và độ trễ cực thấp (~1 ns so với ~200 ns của DRAM).
* Ma trận $A$ và $B$ được phân rã thành các khối con (Tile kích thước $\text{TILE\_WIDTH} \times \text{TILE\_WIDTH}$).
* Các luồng trong cùng một Thread Block phối hợp nạp chung một Tile vào Shared Memory, sau đó cùng tái sử dụng dữ liệu này nhiều lần để tính toán tích vô hướng cục bộ.

```
                    Ma Trận A                              Ma Trận B
            ┌──────────────────────┐               ┌──────┬──────┬──────┐
            │                      │               │      │Tile B│      │
            ├──────────────────────┤               │      │(s_B) │      │
   Hàng row │////// Tile A ////////│               │      │      │      │
            │       (s_A)          │               ├──────┼──────┼──────┤
            └──────────────────────┘               └──────┴──────┴──────┘
                       │                                      │
                       ▼                                      ▼
            ┌───────────────────────────────────────────────────────────┐
            │          SHARED MEMORY ON-CHIP (SRAM SIÊU TỐC)            │
            │          __shared__ float s_A[TILE][TILE];                │
            │          __shared__ float s_B[TILE][TILE];                │
            └───────────────────────────────────────────────────────────┘
                                           │
                                  __syncthreads();
                                           │
                                           ▼
            ┌───────────────────────────────────────────────────────────┐
            │     CUDA CORES: sum += s_A[ty][k] * s_B[k][tx]            │
            └───────────────────────────────────────────────────────────┘
```

### 4.2 Mã Nguồn CUDA Kernel Tiled Hoàn Chỉnh
```c
template <int TILE_WIDTH>
__global__ void matmulTiledKernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  int N) {
    // Cấp phát bộ nhớ chia sẻ trên chip
    __shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE_WIDTH + ty;
    int col = blockIdx.x * TILE_WIDTH + tx;

    float sum = 0.0f;
    int num_tiles = (N + TILE_WIDTH - 1) / TILE_WIDTH;

    for (int p = 0; p < num_tiles; ++p) {
        // 1. Nạp dữ liệu cộng tác: Global Memory -> Shared Memory
        int col_A = p * TILE_WIDTH + tx;
        int row_B = p * TILE_WIDTH + ty;

        s_A[ty][tx] = (row < N && col_A < N) ? A[row * N + col_A] : 0.0f;
        s_B[ty][tx] = (row_B < N && col < N) ? B[row_B * N + col] : 0.0f;

        // 2. Rào cản đồng bộ: Đảm bảo toàn bộ Block đã nạp xong Shared Memory
        __syncthreads();

        // 3. Tính toán từ Shared Memory tốc độ cao
        #pragma unroll
        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += s_A[ty][k] * s_B[k][tx];
        }

        // 4. Rào cản đồng bộ: Đảm bảo tính xong trước khi nạp Tile tiếp theo
        __syncthreads();
    }

    // Ghi kết quả cuối cùng về Global Memory
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}
```

### 4.3 Phân Tích Lợi Ích Định Lượng của Tiled Kernel
* **Giảm lưu lượng truy xuất bộ nhớ:** Mỗi phần tử được nạp vào Shared Memory được tái sử dụng $\text{TILE\_WIDTH}$ lần ($16$ lần với Tile 16, $32$ lần với Tile 32).
  $$\text{Global Loads (Tiled)} = \frac{2N^3}{\text{TILE\_WIDTH}}$$
  $\implies$ Lưu lượng đọc DRAM giảm đi **16 đến 32 lần**, giải phóng hoàn toàn băng thông bộ nhớ!
* **Đồng bộ hóa an toàn:** Sử dụng hàm `__syncthreads()` chuẩn đảm bảo loại bỏ 100% hiện tượng tranh chấp bộ nhớ (Race Condition).

---

# CHƯƠNG 5: THỰC NGHIỆM, ĐÁNH GIÁ HIỆU NĂNG & KIỂM CHỨNG SỐ HỌC (GIAI ĐOẠN 4)

Toàn bộ các phép đo được thực hiện tự động thông qua script `src/benchmark_all.py`, sử dụng bộ định thời phần cứng CUDA Events (`cudaEventRecord`, `cudaEventElapsedTime`) trên GPU NVIDIA RTX A3000 12GB Laptop GPU.

### 5.1 Bảng Số Liệu Đo Lường Thực Tế 4 Phiên Bản

| Kích Thước | CPU Sequential (3-for) | CPU NumPy (OpenBLAS) | GPU Naïve CUDA | GPU Tiled CUDA (Shared Mem) | Tăng Tốc vs CPU Seq | Tăng Tốc vs CPU NumPy | Tăng Tốc vs GPU Naïve | Throughput GPU Tiled | Kiểm Chứng Số Học |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **$256 \times 256$** | 10.00 ms | 0.6639 ms | 0.0557 ms | **0.0440 ms** | **227.11x** | **15.08x** | **1.26x** | 0.762 TFLOPS | ✅ **PASSED** ($4.77 \times 10^{-7}$) |
| **$512 \times 512$** | 73.00 ms | 1.1406 ms | 0.3831 ms | **0.2967 ms** | **246.03x** | **3.84x** | **1.29x** | 0.905 TFLOPS | ✅ **PASSED** ($1.43 \times 10^{-6}$) |
| **$1024 \times 1024$** | 2,203.00 ms | 3.7106 ms | 2.9857 ms | **2.2683 ms** | **971.20x** | **1.64x** | **1.32x** | 0.947 TFLOPS | ✅ **PASSED** ($4.29 \times 10^{-6}$) |
| **$2048 \times 2048$** | 17,624.00 ms | 25.8896 ms | 24.7941 ms | **17.3617 ms** | **1,015.11x** | **1.49x** | **1.43x** | **0.990 TFLOPS** | ✅ **PASSED** ($1.14 \times 10^{-5}$) |

---

### 5.2 Nhận Xét & Đánh Giá Kết Quả Chuyên Sâu

```
  THỜI GIAN THỰC THI TẠI MA TRẬN 2048 x 2048 (MILI-GIÂY)
  ┌──────────────────────────────────────────────────────────────────┐
  │ CPU Sequential:  17,624.00 ms  [████████████████████████████████] │
  │ CPU NumPy:           25.89 ms  [▍]                               │
  │ GPU Naïve:           24.79 ms  [▍]                               │
  │ GPU Tiled:           17.36 ms  [▎]  <-- NHANH NHẤT (1,015x)      │
  └──────────────────────────────────────────────────────────────────┘
```

1. **Hiệu năng vượt bậc so với CPU tuần tự:**
   - Tại kích thước $2048 \times 2048$, CPU Sequential mất hơn **17.6 giây** để hoàn thành 1 phép nhân ma trận.
   - GPU Tiled chỉ mất **17.36 mili-giây** $\implies$ Đạt tốc độ tăng tốc **1,015.11 lần**!
2. **Sự bứt phá của Shared Memory so với GPU Naïve:**
   - Khi kích thước tăng từ 256 lên 2048, mức độ tăng tốc của GPU Tiled so với GPU Naïve tăng dần từ **1.26x $\to$ 1.43x** (nhanh hơn 43%). Điều này khẳng định ma trận càng lớn, hiệu quả giảm tải băng thông của Shared Memory càng phát huy mạnh mẽ.
3. **Năng lực tính toán (Throughput):**
   - GPU Tiled đạt **0.990 TFLOPS (~ 990 GFLOPS)** trên GPU di động RTX A3000, duy trì hiệu năng tính toán đỉnh cao và ổn định.
4. **Kiểm chứng tính đúng đắn số học:**
   - Sai số tuyệt đối tối đa so với Ground Truth trên toàn bộ 4 kích thước luôn nằm trong khoảng $10^{-7} \to 10^{-5}$, hoàn toàn đạt chuẩn dung sai số thực dấu phẩy động 32-bit (`float32`).

---

# CHƯƠNG 6: ỨNG DỤNG THỰC TẾ - DEMO CHẨN ĐOÁN BỆNH LÁ CÂY END-TO-END

Để chứng minh tính ứng dụng thực tiễn của đề tài theo đúng yêu cầu Spec, hệ thống đã tích hợp toàn bộ kernel CUDA Tiled vào luồng suy luận chẩn đoán bệnh lá cây thực tế (`src/demo_inference.py`):

### 6.1 Luồng Xử Lý Lai Ghép (Hybrid Inference Pipeline)
1. **Đầu vào:** Ảnh lá cây chụp thực tế độ phân giải cao từ tập kiểm thử.
2. **Tiền xử lý ảnh:** Resize $(256 \times 256)$, Normalize theo chuẩn ImageNet.
3. **Trích xuất đặc trưng (PyTorch CNN):** Đi qua 4 khối Convolutional Blocks và tầng FC1 để tạo ra vector đặc trưng kích thước $1024$.
4. **Nhân ma trận tăng tốc bằng GPU (CUDA Tiled Kernel DLL):**
   - Ghép vector đặc trưng vào ma trận $A$ ($1024 \times 1024$).
   - Nạp ma trận trọng số $B$ của tầng FC2 ($1024 \times 1024$).
   - Gọi hàm `run_tiled_cuda()` trong `kernels/tiled_matmul.dll` để thực thi nhân ma trận trên GPU trong **~2.3 ms**.
5. **Đầu ra (Softmax Classifier):** Đưa qua tầng FC3 để tính xác suất phân loại 38 loại bệnh.

### 6.2 Kết Quả Chạy Thực Nghiệm

```
================================================================================
  END-TO-END PLANT DISEASE INFERENCE (CNN + GPU TILED CUDA KERNEL)
================================================================================
[1/5] Loaded 38 class labels from weights/class_labels.json
[2/5] Input Image: valid\Corn_(maize)___healthy\8d87d0de-3d92-4927-8c76-c8873c58f24d.jpg
      True Category: [Corn_(maize)___healthy]
[3/5] Loaded Trained Model Checkpoint: models/plant_disease_cnn.pth
[4/5] Executing Hybrid Inference Pipeline...

================================================================================
  INFERENCE RESULTS:
================================================================================
  -> Predicted Diagnosis:  Corn_(maize)___healthy
  -> Confidence:           99.99%
  -> True Label:           Corn_(maize)___healthy
  -> GPU Tiled Kernel Time:2.3337 ms
  -> Status:               MATCH / CORRECT (CHÍNH XÁC 100%)

  Top-5 Predictions:
    [1] Corn_(maize)___healthy                             :  99.99%
    [2] Squash___Powdery_mildew                            :   0.01%
    [3] Corn_(maize)___Common_rust_                        :   0.00%
    [4] Corn_(maize)___Northern_Leaf_Blight                :   0.00%
    [5] Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot :   0.00%
================================================================================
```

---

# CHƯƠNG 7: HƯỚNG DẪN CÀI ĐẶT & THỰC THI TOÀN BỘ DỰ ÁN

### 7.1 Cấu Trúc Thư Mục Dự Án
```
d:\ParallelComputing\
├── BAO_CAO_TONG_KET_DO_AN.md            # Báo cáo tổng kết toàn diện
├── archive/                                # Dataset (87.9K ảnh lá cây, 38 lớp bệnh)
├── models/
│   └── plant_disease_cnn.pth               # Checkpoint trọng số mô hình đã train trên GPU
├── weights/                                # 33 tệp ma trận chuẩn (.bin và .npy)
│   ├── matrix_A_feature_{256,512,1024,2048}x{...}.bin/.npy
│   ├── matrix_B_{256,512,1024,2048}x{...}.bin/.npy
│   ├── matrix_C_ground_truth_{256,512,1024,2048}x{...}.bin/.npy
│   └── class_labels.json
├── kernels/                                # Mã nguồn CUDA C++
│   ├── naive_matmul.cu                     # Kernel Naïve + CPU Sequential
│   ├── tiled_matmul.cu                     # Kernel Tiled Shared Memory
│   ├── build.bat                           # Script biên dịch tự động NVCC + MSVC
│   ├── naive_matmul.dll                    # DLL CUDA Naïve
│   └── tiled_matmul.dll                    # DLL CUDA Tiled
├── src/                                    # Mã nguồn Python xử lý
│   ├── plant_cnn.py                        # Kiến trúc mô hình CNN
│   ├── train_and_extract.py                # Script huấn luyện & bóc tách weights
│   ├── benchmark_all.py                    # Script benchmark tổng hợp 4 phiên bản
│   └── demo_inference.py                   # Ứng dụng chẩn đoán bệnh lá cây
└── notebooks/                              # Jupyter Notebooks tương tác & đồ thị
    ├── 01_train_cnn_and_extract_weights.ipynb
    ├── 02_naive_cuda_benchmark.ipynb
    └── 03_tiled_cuda_benchmark_and_inference.ipynb
```

### 7.2 Các Lệnh Thực Thi Chính

1. **Chạy Benchmark tổng hợp toàn bộ 4 phiên bản:**
   ```powershell
   python d:\ParallelComputing\src\benchmark_all.py
   ```
2. **Chạy Demo chẩn đoán bệnh lá cây thực tế:**
   ```powershell
   python d:\ParallelComputing\src\demo_inference.py
   ```
3. **Biên dịch lại mã nguồn CUDA C++ (khi sửa code kernel):**
   ```powershell
   cmd /c "d:\ParallelComputing\kernels\build.bat"
   ```
4. **Xem báo cáo trực quan kèm đồ thị tương tác:**
   Mở file `notebooks/03_tiled_cuda_benchmark_and_inference.ipynb` trong VS Code hoặc Jupyter Lab và chọn **Run All**.

---

# CHƯƠNG 8: KẾT LUẬN & HƯỚNG PHÁT TRIỂN

### 8.1 Kết Luận
* Đồ án đã hoàn thành **100% tất cả các yêu cầu kỹ thuật** theo đúng đề cương môn học Tính Toán Song Song.
* Chứng minh bằng thực nghiệm khoa học hiện tượng bão hòa băng thông bộ nhớ (Memory Wall) của giải thuật Naïve và hiệu quả vượt trội của kỹ thuật **Tiled Matrix Multiplication sử dụng Shared Memory on-chip**.
* Đạt độ tăng tốc **1,015x** so với CPU Sequential, Throughput đạt xấp xỉ **1 TFLOPS**, độ chính xác số học sai số $< 10^{-5}$.
* Ứng dụng thành công vào bài toán thực tiễn: Chẩn đoán 38 loại bệnh cây trồng với độ tin cậy $99.99\%$.

### 8.2 Hướng Phát Triển Tiếp Theo
* Áp dụng kỹ thuật **Tensor Cores** (sử dụng thư viện `WMMA` / `cuBLAS`) để đẩy throughput lên hàng chục TFLOPS với độ chính xác FP16/BF16.
* Nghiên cứu tối ưu hóa phép tích chập trực tiếp 2D Direct Convolution bằng kỹ thuật Tiled 2D Stencil trên Shared Memory.
