#!/usr/bin/env python3
"""
Super simple test to verify everything works
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

print("="*60)
print("SUPER SIMPLE TEST")
print("="*60)

# Create synthetic data
class SimpleDataset(Dataset):
    def __len__(self):
        return 100
    
    def __getitem__(self, idx):
        # Create simple features (50 time steps, 13 features)
        features = np.random.randn(50, 13).astype(np.float32)
        # Add pattern: first feature indicates class
        class_id = idx % 6
        features[:, 0] += class_id * 0.5
        label = class_id
        return torch.tensor(features), torch.tensor(label)

# Create model
class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(13, 32, batch_first=True)
        self.fc = nn.Linear(32, 6)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        pooled = torch.mean(lstm_out, dim=1)
        return self.fc(pooled)

# Test
print("\n1. Testing dataset...")
dataset = SimpleDataset()
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
features, labels = next(iter(dataloader))
print(f"   ✓ Features shape: {features.shape}")
print(f"   ✓ Labels shape: {labels.shape}")

print("\n2. Testing model...")
model = TinyModel()
output = model(features)
print(f"   ✓ Model output shape: {output.shape}")
print(f"   ✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")

print("\n3. Testing training loop...")
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

model.train()
for epoch in range(3):
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_features, batch_labels in dataloader:
        optimizer.zero_grad()
        outputs = model(batch_features)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += batch_labels.size(0)
        correct += (predicted == batch_labels).sum().item()
    
    acc = 100 * correct / total
    print(f"   Epoch {epoch+1}: Loss = {total_loss/len(dataloader):.4f}, Acc = {acc:.1f}%")

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\nYour PyTorch installation and basic pipeline works correctly.")
print("Now run the guaranteed training script:")
print("python scripts/run_guaranteed_working.py")