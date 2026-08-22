# Phân Tích & Đánh Giá Tài Liệu Kỹ Thuật — Dự Án Tính Toán Song Song

> **Cập nhật lần cuối:** 2026-08-22 — Đã phân tích dataset thực tế từ `archive.zip`

## 1. Tổng Quan Dự Án

| Thuộc tính | Chi tiết |
|---|---|
| **Tên đề tài** | Nhân ma trận Tiled cho Mạng Nơ-ron Tích chập (CNN) |
| **Mô tả** | Tối ưu hóa Tích chập ảnh 2D bằng kỹ thuật Tiling & Shared Memory trong chuẩn đoán bệnh lá cây |
| **Dataset** | New Plant Diseases Dataset (Augmented) |
| **Thời gian** | 14 ngày (4 giai đoạn) |
| **Ngôn ngữ** | Python/C#, CUDA C/C++ |

---

## 2. Kiểm Tra Tài Nguyên Hệ Thống Hiện Tại

| Tài nguyên | Trạng thái | Ghi chú |
|---|---|---|
| **GPU** | ✅ NVIDIA RTX A3000 12GB Laptop | Ampere architecture, đủ mạnh cho dự án |
| **CUDA Driver** | ✅ v596.47 (CUDA 13.2) | Phiên bản rất mới |
| **VRAM** | ✅ 12,288 MiB | Dư sức cho ma trận lớn |
| **Python** | ✅ 3.14.7 | Đã cài đặt |
| **pip** | ✅ 26.2.1 | Đã cài đặt |
| **CUDA Toolkit (nvcc)** | ✅ v13.3 (release 13.3, V13.3.73) | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` |
| **Nsight Compute** | ✅ 2026.2.1 | Profiling & debugging tool |
| **CUDA PATH** | ✅ Đã cấu hình | `bin\`, `bin\x64\` đã có trong System PATH |
| **Dataset** | ✅ Đã giải nén (2.70 GB zip → 1.36 GB extracted) | 38 lớp, 87,867 ảnh tổng (train+valid) + 33 test |

> [!NOTE]
> **CUDA Toolkit v13.3 đã được cài đặt thành công!** Tất cả thành phần (nvcc, libraries, headers, Nsight Compute) đều có sẵn. PATH đã được cấu hình trong System Environment — nếu `nvcc` chưa nhận trong terminal hiện tại, chỉ cần **restart terminal/IDE** để load lại PATH.
>
> ⚠️ **Lưu ý tương thích:** Driver CUDA version = 13.2, Toolkit version = 13.3. Toolkit mới hơn driver, nhưng NVIDIA đảm bảo forward compatibility — **không ảnh hưởng** đến runtime execution.

---

## 3. Phân Tích Chi Tiết Dataset — New Plant Diseases Dataset (Augmented)

> [!NOTE]
> Dataset đã được giải nén từ [archive.zip](file:///d:/ParallelComputing/archive.zip) tại `d:\ParallelComputing\archive\`

### 3.1 Tổng quan Dataset

| Thuộc tính | Giá trị |
|---|---|
| **Tên** | New Plant Diseases Dataset (Augmented) |
| **Nguồn gốc** | Kaggle — PlantVillage Dataset (augmented version) |
| **Tổng số ảnh** | **87,900** (70,295 train + 17,572 valid + 33 test) |
| **Số lớp (classes)** | **38** (14 loài cây × nhiều loại bệnh + healthy) |
| **Kích thước ảnh** | **256 × 256 pixels** (đồng nhất toàn bộ) |
| **Định dạng** | JPEG (.jpg), RGB 3 channels |
| **Dung lượng giải nén** | Train: 1.06 GB, Valid: 0.27 GB, Test: ~0.5 MB |
| **Dung lượng ZIP** | 2.70 GB |
| **Cấu trúc** | ImageFolder (mỗi class = 1 thư mục) |

### 3.2 Phân Bố Dữ Liệu Theo Split

```mermaid
pie title Phân bố dữ liệu theo Split
    "Train (70,295)" : 70295
    "Valid (17,572)" : 17572
    "Test (33)" : 33
```

| Split | Số ảnh | Số lớp | Min/lớp | Max/lớp | Trung bình/lớp | Tỷ lệ |
|---|---|---|---|---|---|---|
| **Train** | 70,295 | 38 | 1,642 | 2,022 | 1,850 | 80% |
| **Valid** | 17,572 | 38 | 410 | 505 | 462 | 20% |
| **Test** | 33 | — (flat) | — | — | — | ~0% |

> [!IMPORTANT]
> **Test set chỉ có 33 ảnh** (không chia theo class, flat directory). Cần tạo thêm test set từ valid hoặc dùng valid set làm test. Đây **không phải vấn đề lớn** vì mục tiêu chính của dự án là benchmark nhân ma trận, không phải đạt accuracy cao nhất trên model.

### 3.3 Chi Tiết 38 Lớp Bệnh

| # | Loài cây | Tình trạng | Train | Valid |
|---|---|---|---|---|
| 1 | Apple | Apple Scab | 2,016 | 504 |
| 2 | Apple | Black Rot | 1,987 | 497 |
| 3 | Apple | Cedar Apple Rust | 1,760 | 440 |
| 4 | Apple | Healthy | 2,008 | 502 |
| 5 | Blueberry | Healthy | 1,816 | 454 |
| 6 | Cherry | Healthy | 1,826 | 456 |
| 7 | Cherry | Powdery Mildew | 1,683 | 421 |
| 8 | Corn | Cercospora (Gray Leaf Spot) | 1,642 | 410 |
| 9 | Corn | Common Rust | 1,907 | 477 |
| 10 | Corn | Northern Leaf Blight | 1,908 | 477 |
| 11 | Corn | Healthy | 1,859 | 465 |
| 12 | Grape | Black Rot | 1,888 | 472 |
| 13 | Grape | Esca (Black Measles) | 1,920 | 480 |
| 14 | Grape | Leaf Blight (Isariopsis) | 1,722 | 430 |
| 15 | Grape | Healthy | 1,692 | 423 |
| 16 | Orange | Haunglongbing (Citrus Greening) | 2,010 | 503 |
| 17 | Peach | Bacterial Spot | 1,838 | 459 |
| 18 | Peach | Healthy | 1,728 | 432 |
| 19 | Pepper (Bell) | Bacterial Spot | 1,913 | 478 |
| 20 | Pepper (Bell) | Healthy | 1,988 | 497 |
| 21 | Potato | Early Blight | 1,939 | 485 |
| 22 | Potato | Late Blight | 1,939 | 485 |
| 23 | Potato | Healthy | 1,824 | 456 |
| 24 | Raspberry | Healthy | 1,781 | 445 |
| 25 | Soybean | Healthy | 2,022 | 505 |
| 26 | Squash | Powdery Mildew | 1,736 | 434 |
| 27 | Strawberry | Leaf Scorch | 1,774 | 444 |
| 28 | Strawberry | Healthy | 1,824 | 456 |
| 29 | Tomato | Bacterial Spot | 1,702 | 425 |
| 30 | Tomato | Early Blight | 1,920 | 480 |
| 31 | Tomato | Late Blight | 1,851 | 463 |
| 32 | Tomato | Leaf Mold | 1,882 | 470 |
| 33 | Tomato | Septoria Leaf Spot | 1,745 | 436 |
| 34 | Tomato | Spider Mites (Two-spotted) | 1,741 | 435 |
| 35 | Tomato | Target Spot | 1,827 | 457 |
| 36 | Tomato | Yellow Leaf Curl Virus | 1,961 | 490 |
| 37 | Tomato | Mosaic Virus | 1,790 | 448 |
| 38 | Tomato | Healthy | 1,926 | 481 |

### 3.4 Đánh Giá Mức Độ Phù Hợp Cho Dự Án

#### ✅ Điểm mạnh — Rất phù hợp

| Tiêu chí | Đánh giá | Lý do |
|---|---|---|
| **Kích thước ảnh đồng nhất** | ⭐⭐⭐⭐⭐ | Toàn bộ 256×256 → không cần resize, trực tiếp tạo ma trận |
| **Cân bằng lớp (class balance)** | ⭐⭐⭐⭐⭐ | Min 1,642 — Max 2,022 (chênh lệch <20%) → rất cân bằng |
| **Số lượng đủ lớn** | ⭐⭐⭐⭐ | 70K+ ảnh đủ để benchmark performance ở nhiều batch size |
| **Định dạng chuẩn** | ⭐⭐⭐⭐⭐ | JPEG RGB, ImageFolder structure → dùng trực tiếp với TF/PyTorch |
| **Ứng dụng thực tế** | ⭐⭐⭐⭐ | Chẩn đoán bệnh lá cây = bài toán nông nghiệp thực tế |
| **Tính học thuật** | ⭐⭐⭐⭐⭐ | Dataset phổ biến, nhiều paper sử dụng → dễ tham khảo |

#### ⚠️ Lưu ý

| Tiêu chí | Đánh giá | Giải pháp |
|---|---|---|
| **Test set quá nhỏ** | ⭐⭐ | Tách 10% từ valid hoặc dùng valid làm test |
| **Ảnh augmented** | ⭐⭐⭐ | Data đã được augment → train set có thể chứa ảnh tương tự nhau |
| **Kích thước 256×256** | ⭐⭐⭐⭐ | Vừa đủ cho CNN, nhưng ma trận nhỏ → speedup GPU có thể không ấn tượng nếu chỉ dùng kích thước gốc |

#### 🔗 Ánh Xạ Dataset → Ma Trận Cho Nhân Ma Trận

Đây là cách dataset kết nối với bài toán nhân ma trận trong dự án:

```
Ảnh lá cây (256×256×3 JPEG)
    │
    ▼
[Tiền xử lý] → Flatten/Reshape → Ma trận A (batch × features)
    │                                  hoặc (256 × 256) per channel
    │
[CNN Model] → Trích xuất weights → Ma trận B (features × classes)
    │                                  hoặc conv filter weights
    │
    ▼
C = A × B  ← ĐÂY là phép nhân cần tối ưu bằng CUDA Tiling
```

**Kích thước ma trận thực tế từ dataset:**

| Scenario | Ma trận A | Ma trận B | Ma trận C | Ghi chú |
|---|---|---|---|---|
| Per-image, per-channel | 256 × 256 | 256 × 256 | 256 × 256 | Nhỏ, dùng cho demo |
| Batch processing (N ảnh) | N × 196608 | 196608 × 38 | N × 38 | FC layer cuối |
| Conv2D layer | varies | varies | varies | Phức tạp nhất |
| **Benchmark thuần** | 256→2048 | 256→2048 | 256→2048 | Tăng dần để đo speedup |

> [!TIP]
> **Khuyến nghị:** Vì ảnh gốc là 256×256, nên dùng **dãy kích thước ma trận vuông: 256, 512, 1024, 2048** cho benchmark. Kích thước 256 khớp với ảnh gốc (1 channel), các kích thước lớn hơn mô phỏng batch processing hoặc layer lớn hơn.

### 3.5 Cấu Trúc Thư Mục Dataset

```
d:\ParallelComputing\archive\
├── New Plant Diseases Dataset(Augmented)/
│   └── New Plant Diseases Dataset(Augmented)/
│       ├── train/                    # 70,295 ảnh, 38 thư mục class
│       │   ├── Apple___Apple_scab/   # 2,016 ảnh
│       │   ├── Apple___Black_rot/    # 1,987 ảnh
│       │   ├── ...                   # (36 thư mục khác)
│       │   └── Tomato___healthy/     # 1,926 ảnh
│       └── valid/                    # 17,572 ảnh, 38 thư mục class
│           ├── Apple___Apple_scab/   # 504 ảnh
│           └── ...                   # (tương tự train)
└── test/
    └── test/                         # 33 ảnh, KHÔNG chia class
        ├── AppleCedarRust1.JPG
        ├── TomatoHealthy1.JPG
        └── ...                       # (flat directory)
```

---

## 4. Phân Tích Chi Tiết Từng Giai Đoạn

### Giai đoạn 1: Khởi tạo Dữ liệu & Viết phiên bản CPU (Ngày 1-3)

**Mục tiêu:** Tiền xử lý dữ liệu + xây dựng baseline CPU

**Đánh giá:**

| Khía cạnh | Đánh giá | Chi tiết |
|---|---|---|
| Tính khả thi | ✅ Tốt | Ảnh 256×256 chuẩn, không cần resize phức tạp |
| Thời gian | ⚠️ Hơi chặt | 3 ngày cho cả tiền xử lý + trích xuất weights + viết CPU kernel |
| Rủi ro | Thấp hơn dự kiến | Ảnh đồng nhất kích thước, class cân bằng → tiền xử lý đơn giản |

**Công việc cần làm (cập nhật theo dataset thực tế):**
- Cài đặt dependencies: `opencv-python`, `tensorflow`/`keras`, `numpy`, `pillow`
- Đọc ảnh 256×256 JPEG → normalize float32 [0,1] → Ma trận A (đã đồng nhất, không cần resize)
- Load pre-trained CNN model → trích xuất weights (Matrix B)
- Viết hàm nhân ma trận tuần tự C = A × B trên CPU
- Đo thời gian baseline cho các kích thước: 256, 512, 1024, 2048
- **Dùng subset ~5,000 ảnh cho dev** (chọn 5 class đầu tiên) để tăng tốc iteration

> [!NOTE]
> Tài liệu đề cập cả **CNN** và **MTCNN** — cần quyết định rõ dùng model nào. MTCNN là model detect khuôn mặt, **không phù hợp** cho phân loại bệnh lá cây. Nên dùng một CNN đơn giản (VGG16, ResNet, hoặc MobileNet) đã pre-trained trên PlantVillage.

---

### Giai đoạn 2: Lập trình GPU cơ bản — Naïve CUDA (Ngày 4-6)

**Mục tiêu:** Port bài toán nhân ma trận lên GPU, sử dụng Global Memory

**Đánh giá:**

| Khía cạnh | Đánh giá | Chi tiết |
|---|---|---|
| Tính khả thi | ✅ Tốt | RTX A3000 hỗ trợ tốt |
| Thời gian | ✅ Hợp lý | 3 ngày đủ cho naïve kernel |
| Rủi ro | Cao | Cần cài CUDA Toolkit + PyCUDA/pycuda setup |

**Công việc cần làm:**
- Cài đặt CUDA Toolkit phù hợp với driver v13.2
- Cài đặt PyCUDA: `pip install pycuda`
- Viết Naïve CUDA kernel: mỗi thread tính 1 phần tử C[row][col]
- Quản lý memory transfer: `cudaMemcpy` Host ↔ Device
- Verify kết quả khớp 100% với CPU

> [!IMPORTANT]
> Tài liệu gợi ý 2 hướng tiếp cận: **PyCUDA (Python)** hoặc **DLL (C#)**. Cần quyết định:
> - **PyCUDA** → đơn giản hơn, phù hợp cho dự án học thuật
> - **CUDA C++ → DLL → C#** → phức tạp hơn nhưng production-ready
>
> **Đề xuất:** Dùng **PyCUDA** cho toàn bộ pipeline để đồng nhất với Giai đoạn 1.

---

### Giai đoạn 3: Tối ưu hóa — Tiled Matrix Multiplication & Shared Memory (Ngày 7-10)

**Mục tiêu:** Giải quyết bottleneck I/O bằng Shared Memory — **trọng tâm chính của dự án**

**Đánh giá:**

| Khía cạnh | Đánh giá | Chi tiết |
|---|---|---|
| Tính khả thi | ✅ Tốt | Thuật toán chuẩn, tài liệu tham khảo nhiều |
| Thời gian | ✅ Hợp lý | 4 ngày cho phần trọng tâm |
| Độ khó | 🔴 Cao | Cần hiểu sâu về GPU memory hierarchy |

**Kỹ thuật chính:**
```
Tile size: 16×16 hoặc 32×32
├── __shared__ float tile_A[TILE_SIZE][TILE_SIZE]
├── __shared__ float tile_B[TILE_SIZE][TILE_SIZE]
├── Load tiles từ Global → Shared Memory
├── __syncthreads()  ← đồng bộ trước khi tính
├── Tính partial product
├── __syncthreads()  ← đồng bộ trước khi load tile tiếp
└── Accumulate kết quả → C[row][col]
```

**Lưu ý kỹ thuật quan trọng:**
- RTX A3000 (Ampere) có **48KB shared memory mặc định** per block
- Tile 32×32 × float32 × 2 tiles = 8KB → rất thoải mái
- Nên benchmark cả 16×16 và 32×32 để so sánh

---

### Giai đoạn 4: Benchmark & Báo cáo (Ngày 11-14)

**Mục tiêu:** Đo lường hiệu năng + hoàn thiện báo cáo

**Đánh giá:**

| Khía cạnh | Đánh giá | Chi tiết |
|---|---|---|
| Tính khả thi | ✅ Tốt | Các API CUDA Event đã có sẵn |
| Thời gian | ✅ Hợp lý | 4 ngày cho benchmark + báo cáo |
| Rủi ro | Thấp | Phần này chủ yếu là đo lường và viết |

**Metrics cần thu thập:**

| Metric | CPU | GPU Naïve | GPU Tiled |
|---|---|---|---|
| Thời gian (ms) | Baseline | ? | ? |
| Speedup | 1.0x | ?x | ?x |
| Throughput (GFLOPS) | ? | ? | ? |
| Memory Bandwidth (GB/s) | N/A | ? | ? |

---

## 5. Đánh Giá Tổng Thể Tài Liệu & Dataset

### ✅ Điểm mạnh
- **Cấu trúc rõ ràng:** 4 giai đoạn logic, từ đơn giản → phức tạp
- **Đầu vào/Đầu ra cụ thể** cho mỗi giai đoạn
- **Dataset chất lượng cao:** 87K+ ảnh, 38 lớp cân bằng, kích thước đồng nhất 256×256
- **Mục tiêu rõ ràng:** So sánh 3 phiên bản (CPU, Naïve GPU, Tiled GPU)
- **Dataset → Ma trận tự nhiên:** Ảnh 256×256 → ma trận vuông, rất phù hợp cho Tiled Matrix Multiplication

### ⚠️ Điểm cần cải thiện

| Vấn đề | Mức độ | Giải pháp đề xuất |
|---|---|---|
| Nhầm lẫn CNN/MTCNN | Trung bình | Dùng CNN chuẩn (ResNet/MobileNet), bỏ MTCNN |
| Chưa xác định rõ kích thước ma trận | Cao → **Đã giải quyết** | Dùng 256×256 (gốc), 512, 1024, 2048 cho benchmark |
| Test set chỉ 33 ảnh, flat directory | Trung bình | Tách 10% từ valid set làm test |
| Thiếu kế hoạch xử lý edge cases | Trung bình | Ma trận không chia hết cho TILE_SIZE |
| Chưa đề cập error handling | Thấp | Thêm CUDA error checking |
| "Chuẩn đoán" → "Chẩn đoán" | Thấp | Lỗi chính tả nhỏ |

### 🔴 Rủi ro chính

1. ~~**CUDA Toolkit chưa cài**~~ → ✅ **Đã giải quyết** (v13.3 đã cài)
2. **Dataset 70K+ ảnh** → dùng subset 5K cho dev, full cho final benchmark
3. **Thiếu kinh nghiệm CUDA** có thể khiến GĐ 2-3 kéo dài
4. **Ma trận 256×256 có thể quá nhỏ** → GPU overhead lớn hơn computation → cần benchmark thêm kích thước lớn

---

## 6. Open Questions — Cần Xác Nhận Trước Khi Triển Khai

> [!IMPORTANT]
> Các câu hỏi sau cần được trả lời trước khi bắt đầu code:

1. **Ngôn ngữ chính:** Dùng **Python + PyCUDA** hay **C# + CUDA DLL**? (Đề xuất: Python)
2. **Model CNN:** Dùng model nào làm nguồn trọng số? (Đề xuất: MobileNetV2 pre-trained on ImageNet, fine-tune trên PlantVillage)
3. **Kích thước ma trận benchmark:** Dùng **256, 512, 1024, 2048** (đã cập nhật theo ảnh gốc 256×256)?
4. **Tile size:** Dùng 16×16 hay 32×32 hay benchmark cả hai?
5. **Subset dataset:** Dùng ~5,000 ảnh (5 lớp đầu) cho dev, full 70K cho final benchmark?
6. **Yêu cầu báo cáo:** "4 yêu cầu của môn học" cụ thể là gì?

---

## 7. Đề Xuất Kế Hoạch Triển Khai

### Proposed Technology Stack

```
Python 3.14 + PyCUDA
├── numpy          → xử lý ma trận
├── opencv-python  → đọc/xử lý ảnh
├── tensorflow     → load pre-trained CNN
├── pycuda         → CUDA kernel integration
├── matplotlib     → vẽ biểu đồ benchmark
└── jupyter        → notebook cho báo cáo (optional)
```

### Proposed File Structure

```
d:\ParallelComputing\
├── Tài liệu phân tích kỹ thuật.docx
├── archive/                          # Dataset (đã có)
│   ├── New Plant Diseases Dataset(Augmented)/
│   └── test/
├── src/
│   ├── data_preprocessing.py         # Giai đoạn 1: Đọc & xử lý ảnh
│   ├── model_weights.py              # Giai đoạn 1: Trích xuất weights
│   ├── cpu_matmul.py                 # Giai đoạn 1: Nhân ma trận CPU
│   ├── naive_gpu_matmul.py           # Giai đoạn 2: Naïve CUDA kernel
│   ├── tiled_gpu_matmul.py           # Giai đoạn 3: Tiled CUDA kernel
│   ├── benchmark.py                  # Giai đoạn 4: So sánh hiệu năng
│   └── plant_disease_pipeline.py     # Pipeline end-to-end
├── kernels/
│   ├── naive_matmul.cu               # CUDA source (Naïve)
│   └── tiled_matmul.cu               # CUDA source (Tiled)
├── results/
│   ├── benchmark_results.csv
│   └── charts/
├── docs/
│   ├── report.docx                   # Báo cáo môn học
│   └── slides.pptx                   # Slide thuyết trình
└── requirements.txt
```

### Bước Đầu Tiên Cần Làm Ngay

1. **Cài đặt CUDA Toolkit** phù hợp với driver 596.47
2. **Cài đặt Python dependencies** (`requirements.txt`)
3. **Tạo cấu trúc thư mục** dự án
4. **Viết script tiền xử lý** dataset (sampling subset cho dev/test nhanh)

---

## 8. Verification Plan

### Automated Tests
- Unit test cho CPU matrix multiplication (so sánh với `numpy.dot`)
- Numerical accuracy test: GPU output vs CPU output (tolerance < 1e-5)
- Benchmark test: chạy tự động trên nhiều kích thước ma trận

### Manual Verification
- Kiểm tra visual: ảnh đầu vào → prediction → đúng/sai
- So sánh biểu đồ speedup với lý thuyết
- Review code CUDA kernel cho memory safety
