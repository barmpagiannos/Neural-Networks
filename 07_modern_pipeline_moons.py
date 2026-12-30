# -*- coding: utf-8 -*-
"""7: Το σύγχρονο pipeline (make_moons)"""

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split


torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device = {device}\n")

# Δημιουργία δεδομένων. 200 σημεία moons.
X_np, y_np = make_moons(n_samples=200, noise=0.15, random_state=42)

plt.scatter(X_np[:,0], X_np[:,1], c=y_np, cmap="bwr", edgecolors="k")
plt.title("Όλα τα δεδομένα")
plt.show()

# Train/test split.
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_np, y_np, test_size=0.2, random_state=42
)

print()
plt.scatter(X_train_np[:,0], X_train_np[:,1], c=y_train_np, cmap="bwr", edgecolors="k")
plt.title("Δεδομένα εκπαίδευσης")
plt.show()

# Μετατροπή των διανυσμάτων εκπαίδευσης σε tensors.
# Tο y παίρνει σχήμα (N, 1) με .unsqueeze(1).
X_train = torch.tensor(X_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)

X_test = torch.tensor(X_test_np, dtype=torch.float32)
y_test = torch.tensor(y_test_np, dtype=torch.float32).unsqueeze(1)

# Δημιουργώ το train_dataset.
# Το TensorDataset δένει κάθε δείγμα X με την ετικέτα του y.
train_dataset = TensorDataset(X_train, y_train)

# Το DataLoader χωρίζει τα δεδομένα σε 32 πακέτα (mini-batches)
# και τα ανακατεύει σε κάθε εποχή.
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Αρχιτεκτονική του νευρωνικού δικτύου.
# Χρησιμοποιώ nn.Sequential.
class MoonsMLP(nn.Module):
  def __init__(self):
    super().__init__()
    # Το nn.Sequential εκτελεί τα επίπεδα με τη σειρά.
    self.net = nn.Sequential(
        nn.Linear(2,16), # 1ο κρυφό επίπεδο. 2 είσοδοι και 16 κρυφοί νευρώνες.
        nn.ReLU(),
        nn.Linear(16,16), # 2ο κρυφό επίπεδο.
        nn.ReLU(),
        nn.Linear(16,1) # Έξοδος 1 logit.
    )

  def forward(self, x):
    return self.net(x)

# Το μοντέλο μου.
model = MoonsMLP().to(device)
print(f"\nΔομή μοντέλου:\n{model}\n")

# Binary Cross Entropy loss.
criterion = nn.BCEWithLogitsLoss()

# Adam optimizer.
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 100

# Training loop.
for epoch in range(1, epochs + 1):
  model.train() # Βάζω το μοντέλο σε λειτουργία εκπαίδευσης.
  running_loss = 0.0

  # Επανάληψη πάνω στα mini-batches των 32 δειγμάτων έκαστο.
  for batch_X, batch_y in train_loader:
    batch_X, batch_y = batch_X.to(device), batch_y.to(device)

    logits = model(batch_X)
    loss = criterion(logits, batch_y) # Loss.

    optimizer.zero_grad()
    loss.backward() # Backprop.
    optimizer.step() # Update.

    running_loss += loss.item()

  # Μέσο loss για όλη την εποχή.
  avg_loss = running_loss / len(train_loader)

  if epoch == 1 or epoch % 20 == 0:
    print(f"Epoch {epoch:3d}/{epochs} | Train Loss: {avg_loss:.4f}")

model.eval() # Βάζω το μοντέλο σε λειτουργία αξιολόγησης.
with torch.no_grad():
  test_logits = model(X_test)
  # Επειδή το μοντέλο βγάζει logits, εφαρμόζουμε sigmoid για να
  # πάρουμε πιθανότητες στο διάστημα (0,1).
  test_probs = torch.sigmoid(test_logits)
  test_preds = (test_probs >= 0.5).float()

  test_acc = (test_preds == y_test).float().mean().item()
  print(f"Test Accuracy (σε {len(y_test)} άγνωστα σημεία): {test_acc * 100:.2f}%")

#####################################################################
#####################################################################
#####################################################################
### Οπτικοποίηση ορίων απόφασης.
# 1. Δημιουργία πυκνού πλέγματος σημείων (grid) που καλύπτει όλο το επίπεδο
x_min, x_max = X_np[:, 0].min() - 0.5, X_np[:, 0].max() + 0.5
y_min, y_max = X_np[:, 1].min() - 0.5, X_np[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

# 2. Μετατροπή του πλέγματος σε PyTorch Tensor σχήματος (90000, 2)
grid = np.c_[xx.ravel(), yy.ravel()]
grid_tensor = torch.tensor(grid, dtype=torch.float32, device=device)

# 3. Πρόβλεψη πιθανοτήτων για κάθε σημείο του πλέγματος
model.eval()
with torch.no_grad():
    grid_logits = model(grid_tensor)
    grid_probs = torch.sigmoid(grid_logits).cpu().numpy()

# Επαναφορά του σχήματος σε (300, 300) για να το σχεδιάσει η contourf
Z = grid_probs.reshape(xx.shape)

# 4. Σχεδίαση περιοχών απόφασης & δεδομένων
plt.figure(figsize=(8, 6))

# Χρωματισμός υποβάθρου με βάση την πιθανότητα (0 -> μπλε, 1 -> κόκκινο)
plt.contourf(xx, yy, Z, levels=50, cmap="bwr", alpha=0.45)

# Το ακριβές όριο απόφασης εκεί που η πιθανότητα = 0.5 (μαύρη γραμμή)
plt.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)

# Προσθήκη των σημείων εκπαίδευσης (κύκλοι) και ελέγχου (τρίγωνα)
plt.scatter(X_train_np[:, 0], X_train_np[:, 1], c=y_train_np,
            cmap="bwr", edgecolors="k", label="Train")
plt.scatter(X_test_np[:, 0], X_test_np[:, 1], c=y_test_np,
            cmap="bwr", edgecolors="yellow", marker="^", s=70, label="Test")

plt.title("Όριο Απόφασης MLP (make_moons)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()
