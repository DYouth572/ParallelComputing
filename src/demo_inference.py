import os
import sys
import json
import random
import ctypes
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

# Force UTF-8 on Windows terminal
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.append(current_dir)
from plant_cnn import PlantDiseaseCNN

def load_tiled_cuda_lib():
    dll_path = os.path.join(base_dir, "kernels", "tiled_matmul.dll")
    lib = ctypes.CDLL(dll_path)
    lib.run_tiled_cuda.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int
    ]
    lib.run_tiled_cuda.restype = ctypes.c_float
    return lib

def run_end_to_end_inference(image_path: str = None):
    print("="*80)
    print("  END-TO-END PLANT DISEASE INFERENCE (CNN + GPU TILED CUDA KERNEL)")
    print("="*80)
    
    # 1. Load Class Labels
    labels_path = os.path.join(base_dir, "weights", "class_labels.json")
    with open(labels_path, "r", encoding="utf-8") as f:
        class_labels = json.load(f)
    print(f"[1/5] Loaded {len(class_labels)} class labels from weights/class_labels.json")
    
    # 2. Pick Random Image if not provided
    valid_dir = os.path.join(base_dir, "archive", "New Plant Diseases Dataset(Augmented)", "New Plant Diseases Dataset(Augmented)", "valid")
    if image_path is None or not os.path.exists(image_path):
        all_classes = os.listdir(valid_dir)
        random_cls = random.choice(all_classes)
        cls_dir = os.path.join(valid_dir, random_cls)
        random_img = random.choice(os.listdir(cls_dir))
        image_path = os.path.join(cls_dir, random_img)
        ground_truth_label = random_cls
    else:
        ground_truth_label = "Custom Image"
        
    print(f"[2/5] Input Image: {image_path}")
    print(f"      True Category: [{ground_truth_label}]")
    
    # 3. Load CNN Model Checkpoint
    model_path = os.path.join(base_dir, "models", "plant_disease_cnn.pth")
    model = PlantDiseaseCNN(num_classes=len(class_labels))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    print(f"[3/5] Loaded Trained Model Checkpoint: {model_path}")
    
    # 4. Image Preprocessing
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert("RGB")
    tensor_img = transform(img).unsqueeze(0) # (1, 3, 256, 256)
    
    # 5. Hybrid Inference: CNN Features -> CUDA Tiled Kernel for FC2 -> FC3 Output
    print("[4/5] Executing Hybrid Inference Pipeline...")
    with torch.no_grad():
        # Step A: CNN Feature Extractor + FC1
        feat = model.features(tensor_img)
        feat_flat = torch.flatten(feat, 1)
        act_fc1 = model.relu1(model.fc1(feat_flat)) # Shape: (1, 1024)
        
        # Prepare Matrix A (1024 x 1024, placing activation vector in row 0)
        mat_A = np.zeros((1024, 1024), dtype=np.float32)
        mat_A[0, :] = act_fc1.numpy()[0, :]
        
        # Matrix B: FC2 Weights (1024 x 1024)
        # Note: In PyTorch fc2(x) = x @ W.T. So W_fc2 is (out_features, in_features).
        # For standard multiplication (1x1024) @ (1024x1024), we use W_fc2.T
        w_fc2 = model.fc2.weight.numpy().astype(np.float32) # (1024, 1024)
        mat_B = np.ascontiguousarray(w_fc2.T, dtype=np.float32)
        
        # Step B: Execute GPU Tiled CUDA Kernel (C = A x B)
        lib_tiled = load_tiled_cuda_lib()
        mat_C_gpu = np.zeros((1024, 1024), dtype=np.float32)
        
        a_p = mat_A.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        b_p = mat_B.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        c_p = mat_C_gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        
        kernel_time_ms = lib_tiled.run_tiled_cuda(a_p, b_p, c_p, 1024, 16)
        
        # Step C: Extract Output Vector from Row 0 & Apply ReLU
        fc2_out_vec = mat_C_gpu[0, :]
        fc2_out_tensor = torch.from_numpy(fc2_out_vec).unsqueeze(0)
        if model.fc2.bias is not None:
            fc2_out_tensor += model.fc2.bias
        act_fc2 = model.relu2(fc2_out_tensor) # (1, 1024)
        
        # Step D: Final Classifier FC3
        logits = model.fc3(act_fc2)
        probabilities = torch.softmax(logits, dim=1).numpy()[0]
        
        top5_indices = np.argsort(probabilities)[::-1][:5]
        predicted_idx = top5_indices[0]
        predicted_name = class_labels[str(predicted_idx)]
        confidence = probabilities[predicted_idx] * 100.0
        
    print("\n" + "="*80)
    print("  INFERENCE RESULTS:")
    print("="*80)
    print(f"  -> Predicted Diagnosis:  {predicted_name}")
    print(f"  -> Confidence:           {confidence:.2f}%")
    print(f"  -> True Label:           {ground_truth_label}")
    print(f"  -> GPU Tiled Kernel Time:{kernel_time_ms:.4f} ms")
    print(f"  -> Status:               {'MATCH / CORRECT' if predicted_name == ground_truth_label else 'CHECK'}")
    print("\n  Top-5 Predictions:")
    for rank, idx in enumerate(top5_indices):
        print(f"    [{rank+1}] {class_labels[str(idx)]:<45} : {probabilities[idx]*100:>6.2f}%")
    print("="*80 + "\n")
    
    return predicted_name, confidence, kernel_time_ms

if __name__ == "__main__":
    run_end_to_end_inference()
