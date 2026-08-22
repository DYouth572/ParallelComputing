import os
import sys
import time
import json
import random
import numpy as np

# Force UTF-8 on Windows terminal
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Add src to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from plant_cnn import PlantDiseaseCNN, extract_and_save_all_weights

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed(42)
    base_dir = os.path.abspath(os.path.join(current_dir, ".."))
    
    train_dir = os.path.join(base_dir, "archive", "New Plant Diseases Dataset(Augmented)", "New Plant Diseases Dataset(Augmented)", "train")
    valid_dir = os.path.join(base_dir, "archive", "New Plant Diseases Dataset(Augmented)", "New Plant Diseases Dataset(Augmented)", "valid")
    
    print("="*70)
    print("GPU-ACCELERATED CNN TRAINING & BENCHMARK MATRIX EXTRACTION")
    print("="*70)
    print(f"Base Directory:  {base_dir}")
    print(f"Train Directory: {train_dir}")
    print(f"Valid Directory: {valid_dir}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device:  {device}")
    if torch.cuda.is_available():
        print(f"GPU Hardware:    {torch.cuda.get_device_name(0)}")
        print(f"VRAM Available:  {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    
    # 1. Transforms & Datasets
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    print("\n[1/5] Loading datasets...")
    full_train = datasets.ImageFolder(root=train_dir, transform=train_transforms)
    full_val = datasets.ImageFolder(root=valid_dir, transform=val_transforms)
    
    class_names = full_train.classes
    print(f"  -> Total Classes: {len(class_names)}")
    print(f"  -> Total Train Images: {len(full_train):,}")
    print(f"  -> Total Valid Images: {len(full_val):,}")
    
    # Save class labels JSON
    weights_dir = os.path.join(base_dir, "weights")
    os.makedirs(weights_dir, exist_ok=True)
    with open(os.path.join(weights_dir, "class_labels.json"), "w", encoding="utf-8") as f:
        json.dump({i: name for i, name in enumerate(class_names)}, f, ensure_ascii=False, indent=2)
    print(f"  -> Class labels saved to: weights/class_labels.json")
    
    # Subset: 12,000 train, 3,000 val for high accuracy and fast GPU execution
    train_indices = random.sample(range(len(full_train)), 12000)
    val_indices = random.sample(range(len(full_val)), 3000)
    train_sub = Subset(full_train, train_indices)
    val_sub = Subset(full_val, val_indices)
    
    batch_size = 64
    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    print(f"  -> Training on GPU: {len(train_sub):,} train / {len(val_sub):,} val (Batch Size={batch_size})")
    
    # 2. Model, Loss, Optimizer
    print("\n[2/5] Initializing PlantDiseaseCNN model on GPU...")
    model = PlantDiseaseCNN(num_classes=len(class_names)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  -> Total parameters: {total_params:,}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # 3. Training Loop (4 epochs on GPU takes ~40 seconds)
    epochs = 4
    print(f"\n[3/5] Training for {epochs} epochs on {device}...")
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    checkpoint_path = os.path.join(models_dir, "plant_disease_cnn.pth")
    
    best_acc = 0.0
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        r_loss, correct, total = 0.0, 0, 0
        
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            
            r_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(out, 1)
            correct += torch.sum(preds == lbls.data).item()
            total += lbls.size(0)
            
        t_loss = r_loss / total
        t_acc = (correct / total) * 100.0
        
        # Validation
        model.eval()
        v_loss, v_corr, v_tot = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
                out = model(imgs)
                loss = criterion(out, lbls)
                v_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(out, 1)
                v_corr += torch.sum(preds == lbls.data).item()
                v_tot += lbls.size(0)
                
        val_loss = v_loss / v_tot
        val_acc = (v_corr / v_tot) * 100.0
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            tag = "-> [Checkpoint Saved]"
        else:
            tag = ""
            
        print(f"  Epoch [{epoch+1}/{epochs}] ({time.time()-t0:.1f}s) - Train Loss: {t_loss:.4f}, Acc: {t_acc:.2f}% | Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}% {tag}")
        
    print(f"\n[4/5] Checkpoint saved at: {checkpoint_path} (Best Val Acc: {best_acc:.2f}%)")
    
    # 4. Extract Weights & Matrices
    print("\n[5/5] Extracting weight matrices (256, 512, 1024, 2048) for CUDA...")
    sample_images, _ = next(iter(val_loader))
    sample_images = sample_images.to(device)
    
    extract_and_save_all_weights(model, weights_dir, sample_input=sample_images)
    
    print("\n" + "="*70)
    print("STEP 1 ENHANCEMENT COMPLETED SUCCESSFULLY ON GPU!")
    print("="*70)

if __name__ == "__main__":
    main()
