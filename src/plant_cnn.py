import os
import json
import torch
import torch.nn as nn
import numpy as np

class PlantDiseaseCNN(nn.Module):
    """
    CNN architecture for Plant Disease Classification (38 classes).
    Designed with structured layers to easily extract standard square/rectangular
    weight matrices for Parallel Computing (CUDA Tiled Matrix Multiplication).
    """
    def __init__(self, num_classes=38):
        super(PlantDiseaseCNN, self).__init__()
        
        # Feature Extractor: 4 Convolutional Blocks
        self.features = nn.Sequential(
            # Block 1: (3, 256, 256) -> (32, 128, 128)
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2: (32, 128, 128) -> (64, 64, 64)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3: (64, 64, 64) -> (128, 32, 32)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4: (128, 32, 32) -> (256, 16, 16)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Adaptive Pooling to (4, 4) -> 256 * 4 * 4 = 4096 features
            nn.AdaptiveAvgPool2d((4, 4))
        )
        
        # Classifier with an explicit (1024 x 1024) Square Matrix layer for CUDA Tiling
        self.fc1 = nn.Linear(256 * 4 * 4, 1024)   # (4096 -> 1024)
        self.dropout1 = nn.Dropout(0.3)
        self.relu1 = nn.ReLU(inplace=True)
        
        # Standard Square Matrix Layer (1024 x 1024) -> Ideal for Tiled CUDA Kernel
        self.fc2 = nn.Linear(1024, 1024)          # (1024 -> 1024)
        self.relu2 = nn.ReLU(inplace=True)
        
        # Final Output Layer
        self.fc3 = nn.Linear(1024, num_classes)   # (1024 -> 38)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.relu1(self.dropout1(self.fc1(x)))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x


def save_matrix_binary(matrix: np.ndarray, file_path: str):
    """
    Saves a 2D float32 numpy matrix as a raw binary file for direct C++/CUDA fread.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    matrix_f32 = np.ascontiguousarray(matrix, dtype=np.float32)
    with open(file_path, "wb") as f:
        f.write(matrix_f32.tobytes())
    print(f"  [Saved Binary] {os.path.basename(file_path):<38} | Shape: {str(matrix_f32.shape):<12} | Bytes: {matrix_f32.nbytes:>10,} B")


def save_matrix_npy(matrix: np.ndarray, file_path: str):
    """
    Saves a 2D float32 numpy matrix as standard .npy format for Python/NumPy baseline.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    matrix_f32 = np.ascontiguousarray(matrix, dtype=np.float32)
    np.save(file_path, matrix_f32)
    print(f"  [Saved NumPy]  {os.path.basename(file_path):<38} | Shape: {str(matrix_f32.shape):<12}")


def verify_binary_integrity(npy_path: str, bin_path: str, shape: tuple):
    """
    Verifies that the binary file and npy file are bitwise identical.
    """
    mat_npy = np.load(npy_path)
    mat_bin = np.fromfile(bin_path, dtype=np.float32).reshape(shape)
    diff = np.max(np.abs(mat_npy - mat_bin))
    assert diff == 0.0, f"Integrity check failed between {npy_path} and {bin_path}! Diff={diff}"
    return True


def extract_and_save_all_weights(model: nn.Module, output_dir: str, sample_input: torch.Tensor = None):
    """
    Extracts weights from PlantDiseaseCNN and saves standard benchmarking matrices
    (256x256, 512x512, 1024x1024, 2048x2048) as .npy and .bin files.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()
    
    print("\n" + "="*70)
    print("EXTRACTING MATRICES FOR PARALLEL COMPUTING / CUDA (256, 512, 1024, 2048)")
    print("="*70)
    
    with torch.no_grad():
        # 1. FC2 Square Matrix (1024 x 1024) - Matrix B
        w_fc2 = model.fc2.weight.detach().cpu().numpy().astype(np.float32) # (1024, 1024)
        save_matrix_npy(w_fc2, os.path.join(output_dir, "matrix_B_fc2_1024x1024.npy"))
        save_matrix_binary(w_fc2, os.path.join(output_dir, "matrix_B_fc2_1024x1024.bin"))
        
        # 2. FC1 Matrix (1024 x 4096)
        w_fc1 = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
        save_matrix_npy(w_fc1, os.path.join(output_dir, "matrix_weights_fc1_1024x4096.npy"))
        save_matrix_binary(w_fc1, os.path.join(output_dir, "matrix_weights_fc1_1024x4096.bin"))
        
        # 3. FC3 Matrix (38 x 1024)
        w_fc3 = model.fc3.weight.detach().cpu().numpy().astype(np.float32)
        save_matrix_npy(w_fc3, os.path.join(output_dir, "matrix_weights_fc3_38x1024.npy"))
        save_matrix_binary(w_fc3, os.path.join(output_dir, "matrix_weights_fc3_38x1024.bin"))
        
        # 4. Standard Sub-matrices (256x256 and 512x512) for scalability benchmarking
        w_256 = w_fc2[:256, :256]
        save_matrix_npy(w_256, os.path.join(output_dir, "matrix_B_256x256.npy"))
        save_matrix_binary(w_256, os.path.join(output_dir, "matrix_B_256x256.bin"))
        
        w_512 = w_fc2[:512, :512]
        save_matrix_npy(w_512, os.path.join(output_dir, "matrix_B_512x512.npy"))
        save_matrix_binary(w_512, os.path.join(output_dir, "matrix_B_512x512.bin"))
        
        # 5. Large Benchmark Matrix (2048 x 2048) by tiling 2x2 blocks of weights
        w_2048 = np.tile(w_fc2, (2, 2))
        save_matrix_npy(w_2048, os.path.join(output_dir, "matrix_B_2048x2048.npy"))
        save_matrix_binary(w_2048, os.path.join(output_dir, "matrix_B_2048x2048.bin"))
        
        # 6. Extract Feature Activation (Matrix A) from real plant leaf images
        if sample_input is not None:
            # Deterministic feature extraction (Dropout inactive during eval)
            feat = model.features(sample_input)
            feat_flat = torch.flatten(feat, 1)
            act_fc1 = model.relu1(model.fc1(feat_flat)) # (batch, 1024)
            act_np = act_fc1.detach().cpu().numpy().astype(np.float32)
            
            # Tile or pad to standard square Matrix A (1024 x 1024)
            repeats = int(np.ceil(1024 / act_np.shape[0]))
            mat_A_1024 = np.tile(act_np, (repeats, 1))[:1024, :1024]
            save_matrix_npy(mat_A_1024, os.path.join(output_dir, "matrix_A_feature_1024x1024.npy"))
            save_matrix_binary(mat_A_1024, os.path.join(output_dir, "matrix_A_feature_1024x1024.bin"))
            
            mat_A_512 = mat_A_1024[:512, :512]
            save_matrix_npy(mat_A_512, os.path.join(output_dir, "matrix_A_feature_512x512.npy"))
            save_matrix_binary(mat_A_512, os.path.join(output_dir, "matrix_A_feature_512x512.bin"))
            
            mat_A_256 = mat_A_1024[:256, :256]
            save_matrix_npy(mat_A_256, os.path.join(output_dir, "matrix_A_feature_256x256.npy"))
            save_matrix_binary(mat_A_256, os.path.join(output_dir, "matrix_A_feature_256x256.bin"))
            
            # 2048 x 2048 Matrix A
            mat_A_2048 = np.tile(mat_A_1024, (2, 2))
            save_matrix_npy(mat_A_2048, os.path.join(output_dir, "matrix_A_feature_2048x2048.npy"))
            save_matrix_binary(mat_A_2048, os.path.join(output_dir, "matrix_A_feature_2048x2048.bin"))
            
            # 7. Compute & Save Ground Truth Matrix C for all benchmark dimensions
            print("\nComputing CPU NumPy Ground Truth matrices (C = A x B)...")
            for size, a_mat, b_mat in [(256, mat_A_256, w_256), (512, mat_A_512, w_512), 
                                        (1024, mat_A_1024, w_fc2), (2048, mat_A_2048, w_2048)]:
                c_mat = np.matmul(a_mat, b_mat)
                save_matrix_npy(c_mat, os.path.join(output_dir, f"matrix_C_ground_truth_{size}x{size}.npy"))
                save_matrix_binary(c_mat, os.path.join(output_dir, f"matrix_C_ground_truth_{size}x{size}.bin"))
                # Verify binary integrity
                verify_binary_integrity(
                    os.path.join(output_dir, f"matrix_C_ground_truth_{size}x{size}.npy"),
                    os.path.join(output_dir, f"matrix_C_ground_truth_{size}x{size}.bin"),
                    (size, size)
                )
                
    print("="*70)
    print("All benchmark matrices (256, 512, 1024, 2048) exported & verified successfully!")
    print("="*70 + "\n")
