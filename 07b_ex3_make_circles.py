# -*- coding: utf-8 -*-
"""Άσκηση 3: Ταξινόμηση Ομόκεντρων Κύκλων με Mini-Batches (make_circles)"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split

# Σταθερό seed για αναπαραγωγιμότητα
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# 1. Δημιουργία δεδομένων & οπτικοποίηση
NOISE = 0.08  # <-- Άλλαξέ το σε 0.20 για το πείραμα (Ζητούμενο 5)
X_np, y_np = make_circles(n_samples=500, noise=NOISE, factor=0.45, random_state=42)

plt.figure(figsize=(6, 5))
plt.scatter(X_np[:, 0], X_np[:, 1], c=y_np, cmap="bwr", edgecolors="k", alpha=0.8)
plt.title(f"Ομόκεντροι κύκλοι (noise={NOISE})")
plt.xlabel("x1")
plt.ylabel("x2")
plt.axis("equal")
plt.show()

# Διαχωρισμός σε Train (80% -> 400 σημεία) και Test (20% -> 100 σημεία)
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_np, y_np, test_size=0.2, random_state=42
)

# Μετατροπή σε PyTorch tensors (το y σε σχήμα (N, 1) για BCEWithLogitsLoss)
X_train = torch.tensor(X_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)

X_test = torch.tensor(X_test_np, dtype=torch.float32, device=device)
y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device).unsqueeze(1)

# Dataset & DataLoader με mini-batches των 32
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# 2. Αρχιτεκτονική MLP (2 είσοδοι -> 16 -> 16 -> 1 logit)
class CirclesMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  # Χωρίς Sigmoid — το κάνει εσωτερικά το BCEWithLogitsLoss
        )

    def forward(self, x):
        return self.net(x)

model = CirclesMLP().to(device)


# 3. Εκπαίδευση με BCEWithLogitsLoss & Adam
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
epochs = 100

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    if epoch == 1 or epoch % 20 == 0:
        print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {avg_loss:.4f}")


# 4. Αξιολόγηση στο Test Set (100 άγνωστα σημεία)
model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= 0.5).float()

    test_acc = (test_preds == y_test).float().mean().item()
    print(f"\nTest Accuracy (σε {len(y_test)} άγνωστα σημεία): {test_acc * 100:.2f}%")


# Οπτικοποίηση του ορίου απόφασης (Decision Boundary)
x_min, x_max = X_np[:, 0].min() - 0.3, X_np[:, 0].max() + 0.3
y_min, y_max = X_np[:, 1].min() - 0.3, X_np[:, 1].max() + 0.3

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]
grid_tensor = torch.tensor(grid, dtype=torch.float32, device=device)

model.eval()
with torch.no_grad():
    Z = torch.sigmoid(model(grid_tensor)).cpu().numpy().reshape(xx.shape)

plt.figure(figsize=(7, 6))
plt.contourf(xx, yy, Z, levels=50, cmap="bwr", alpha=0.4)
plt.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)

plt.scatter(X_train_np[:, 0], X_train_np[:, 1], c=y_train_np,
            cmap="bwr", edgecolors="k", alpha=0.8, label="Train")
plt.scatter(X_test_np[:, 0], X_test_np[:, 1], c=y_test_np,
            cmap="bwr", edgecolors="yellow", marker="^", s=75, label="Test")

plt.title(f"Όριο Απόφασης MLP (noise={NOISE} | Test Acc={test_acc * 100:.1f}%)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.axis("equal")
plt.legend()
plt.show()
