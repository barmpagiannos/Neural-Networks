# -*- coding: utf-8 -*-
"""8: Dropout & Early Stopping"""

import numpy as np

import copy
import torch
import torch.nn as nn

import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device = {device}\n")

# Δεδομένα με θόρυβο, για να φαίνεται το overfitting.
X_np, y_np = make_moons(n_samples=160, noise=0.35, random_state=42)

# 60% train, 40% validation.
X_tr_np, X_val_np, y_tr_np, y_val_np = train_test_split(
    X_np, y_np, test_size=0.4, random_state=42
)

# Μετατροπή σε pytorch tensors.
X_train = torch.tensor(X_tr_np, dtype=torch.float32, device=device)
y_train = torch.tensor(y_tr_np, dtype=torch.float32, device=device).unsqueeze(1)

X_val = torch.tensor(X_val_np, dtype=torch.float32, device=device)
y_val = torch.tensor(y_val_np, dtype=torch.float32, device=device).unsqueeze(1)

plt.scatter(X_np[:,0], X_np[:,1], c=y_np, cmap="bwr", edgecolors="k")
plt.title("Όλα τα δεδομένα")
plt.show()

print()
plt.scatter(X_train[:,0], X_train[:,1], c=y_train, cmap="bwr", edgecolors="k")
plt.title("Δεδομένα εκπαίδευσης")
plt.show()

# Αρχιτεκτονική του νευρωνικού δικτύου. 2 -> 64 -> 64 -> 1.
# Έχει 2 κρυφά επίπεδα με 64 νευρώνες έκαστο. Μεγάλο δίκτυο.
class RegularizedMLP(nn.Module):
  def __init__(self, dropout_p=0.0):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(2,64),
        nn.ReLU(),
        nn.Dropout(p=dropout_p), # Σβήνει τυχαία το 30% των νευρώνων κατά την εκπαίδευση.
        nn.Linear(64,64),
        nn.ReLU(),
        nn.Dropout(p=dropout_p),
        nn.Linear(64,1)
    )

  def forward(self, x):
    return self.net(x)

# Το μοντέλο.
model = RegularizedMLP(dropout_p=0.3).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Ρυθμίσεις Early Stopping.
max_epochs = 500
patience = 30 # Πόσες εποχές περιμένουμε χωρίς βελτίωση στο val_loss.
best_val_loss = float("inf") # Κρατάμε το χαμηλότερο val_loss που είδαμε ποτέ.
epochs_without_improve = 0 # Πόσες εποχές πέρασαν χωρίς να δούμε βελτίωση.
best_weights = None # Αντίγραφο των βαρών της καλύτερης εποχής.

train_losses, val_losses = [], []

# Training loop με Dropout και Early Stopping.
for epoch in range(1, max_epochs + 1):
  # Φάση εκπαίδευσης.
  model.train()
  train_logits = model(X_train)
  train_loss = criterion(train_logits, y_train)

  optimizer.zero_grad()
  train_loss.backward()
  optimizer.step()

  # Φάση αξιολόγησης. Με Dropout ανενεργό.
  model.eval()
  with torch.no_grad():
    val_logits = model(X_val)
    val_loss = criterion(val_logits, y_val)

  train_losses.append(train_loss.item())
  val_losses.append(val_loss.item())

  # Λογική Early Stopping.
  if val_loss.item() < best_val_loss:
    best_val_loss = val_loss.item()
    epochs_without_improve = 0
    # Αποθήκευση (deepcopy) των καλύτερων βαρών στη μνήμη.
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = epoch
  else:
    epochs_without_improve += 1

  if epoch == 1 or epoch % 20 == 0:
    print(f"Epoch {epoch:3d} | Train Loss: {train_loss.item():.4f} | Val Loss: {val_loss.item():.4f}")

  # Αν περάσουν patience εποχές χωρίς βελτίωση, σταματάμε.
  if epochs_without_improve >= patience:
    print(f"\n>>> Early Stopping στην εποχή {epoch}! "
          f"Καλύτερη εποχή: {best_epoch} (Val Loss: {best_val_loss:.4f})")
    break

# Επαναφορά καλύτερων βαρών.
model.load_state_dict(best_weights)

model.eval()
with torch.no_grad():
    val_probs = torch.sigmoid(model(X_val))
    val_preds = (val_probs >= 0.5).float()
    val_acc = (val_preds == y_val).float().mean().item()

print(f"Validation Accuracy (με τα καλύτερα βάρη): {val_acc * 100:.2f}%")

plt.figure(figsize=(8, 4))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.axvline(best_epoch - 1, color="green", linestyle="--", label=f"Best Epoch ({best_epoch})")
plt.title("Train vs Validation Loss (Dropout + Early Stopping)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

x_min, x_max = X_np[:, 0].min() - 0.5, X_np[:, 0].max() + 0.5
y_min, y_max = X_np[:, 1].min() - 0.5, X_np[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

# 2. Μετατροπή του πλέγματος σε PyTorch Tensor
grid = np.c_[xx.ravel(), yy.ravel()]
grid_tensor = torch.tensor(grid, dtype=torch.float32, device=device)

# 3. Πρόβλεψη πιθανοτήτων με τα best_weights (Dropout ανενεργό λόγω model.eval())
model.eval()
with torch.no_grad():
    grid_logits = model(grid_tensor)
    grid_probs = torch.sigmoid(grid_logits).cpu().numpy()

Z = grid_probs.reshape(xx.shape)

# 4. Σχεδίαση περιοχών απόφασης & δεδομένων Train / Validation
plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, levels=50, cmap="bwr", alpha=0.45)
plt.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)

plt.scatter(X_tr_np[:, 0], X_tr_np[:, 1], c=y_tr_np,
            cmap="bwr", edgecolors="k", label="Train")
plt.scatter(X_val_np[:, 0], X_val_np[:, 1], c=y_val_np,
            cmap="bwr", edgecolors="yellow", marker="^", s=70, label="Validation")

plt.title(f"Όριο Απόφασης με Best Weights (Epoch {best_epoch})")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()
