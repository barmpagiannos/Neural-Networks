# -*- coding: utf-8 -*-
"""9: Πολυκλασική Ταξινόμηση με CrossEntropyLoss"""

# ==============================================================================
# ΒΗΜΑ 1: Εισαγωγές, seed & συσκευή
# ==============================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Ενεργή συσκευή:", device)


# ==============================================================================
# ΒΗΜΑ 2: Δημιουργία δεδομένων με 3 κλάσεις (make_blobs) & Train/Test Split
# ==============================================================================
X_np, y_np = make_blobs(
    n_samples=300,
    centers=3,          # 3 κλάσεις: 0, 1, 2
    cluster_std=1.2,    # διασπορά γύρω από κάθε κέντρο
    random_state=42
)

X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_np, y_np, test_size=0.2, random_state=42
)

# Οπτικοποίηση δεδομένων
plt.scatter(X_np[:, 0], X_np[:, 1], c=y_np, cmap="viridis", edgecolors="k")
plt.title("Δεδομένα make_blobs (3 κλάσεις)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()

# Προσοχή στη διαφορά!
# - X: float32
# - y: torch.long (ακέραιος 64-bit) και ΜΟΝΟΔΙΑΣΤΑΤΟ (χωρίς .unsqueeze(1))
X_train = torch.tensor(X_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)

X_test = torch.tensor(X_test_np, dtype=torch.float32, device=device)
y_test = torch.tensor(y_test_np, dtype=torch.long, device=device)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)


# ==============================================================================
# ΒΗΜΑ 3: Μοντέλο MLP με έξοδο 3 logits (ΧΩΡΙΣ Softmax στο τέλος!)
# ==============================================================================
class MulticlassMLP(nn.Module):
    def __init__(self, n_in=2, n_hidden=16, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_classes)  # 3 ωμά logits (ένα ανά κλάση)
        )

    def forward(self, x):
        return self.net(x)

model = MulticlassMLP(n_in=2, n_hidden=16, n_classes=3).to(device)
print("\nΔομή μοντέλου:\n", model)


# ==============================================================================
# ΒΗΜΑ 4: CrossEntropyLoss & Adam Optimizer
# ==============================================================================
# Το CrossEntropyLoss εφαρμόζει εσωτερικά LogSoftmax + NLLLoss
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 60
print("-" * 55)


# ==============================================================================
# ΒΗΜΑ 5: Βρόχος Εκπαίδευσης (ίδιο μοτίβο!)
# ==============================================================================
for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        logits = model(batch_X)             # σχήμα: (batch_size, 3)
        loss = criterion(logits, batch_y)   # batch_y σχήμα: (batch_size,)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    if epoch == 1 or epoch % 15 == 0:
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {avg_loss:.4f}")


# ==============================================================================
# ΒΗΜΑ 6: Αξιολόγηση στο Test Set (probabilities με Softmax, κλάση με argmax)
# ==============================================================================
print("-" * 55)
model.eval()
with torch.no_grad():
    test_logits = model(X_test)
    # Αν θέλουμε πιθανότητες (αθροίζουν σε 1.0 σε κάθε γραμμή)
    test_probs = torch.softmax(test_logits, dim=1)
    # Επιλογή της κλάσης με τη μεγαλύτερη τιμή logit (ή πιθανότητα)
    test_preds = torch.argmax(test_logits, dim=1)

    test_acc = (test_preds == y_test).float().mean().item()
    print(f"Test Accuracy (σε {len(y_test)} άγνωστα σημεία): {test_acc * 100:.2f}%\n")

    # Δείγμα από τις πρώτες 5 προβλέψεις
    print("Παράδειγμα πρώτων 5 προβλέψεων:")
    for i in range(5):
        probs_str = [round(p, 3) for p in test_probs[i].cpu().tolist()]
        print(f"Στόχος: {y_test[i].item()} | Πιθανότητες: {probs_str} | Πρόβλεψη: {test_preds[i].item()}")


# ==============================================================================
# ΒΗΜΑ 7: Οπτικοποίηση περιοχών απόφασης (3 κλάσεις)
# ==============================================================================
x_min, x_max = X_np[:, 0].min() - 1.0, X_np[:, 0].max() + 1.0
y_min, y_max = X_np[:, 1].min() - 1.0, X_np[:, 1].max() + 1.0

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)

grid = np.c_[xx.ravel(), yy.ravel()]
grid_tensor = torch.tensor(grid, dtype=torch.float32, device=device)

with torch.no_grad():
    grid_logits = model(grid_tensor)
    grid_preds = torch.argmax(grid_logits, dim=1).cpu().numpy()

Z = grid_preds.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], cmap="viridis", alpha=0.30)

plt.scatter(X_train_np[:, 0], X_train_np[:, 1], c=y_train_np,
            cmap="viridis", edgecolors="k", label="Train")
plt.scatter(X_test_np[:, 0], X_test_np[:, 1], c=y_test_np,
            cmap="viridis", edgecolors="red", marker="^", s=70, label="Test")

plt.title("Περιοχές Απόφασης Multiclass MLP (make_blobs)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()
