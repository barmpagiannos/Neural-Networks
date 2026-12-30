# -*- coding: utf-8 -*-
"""10: Αποθήκευση Βαρών & Inference"""

# ==============================================================================
# ΒΗΜΑ 1: Εισαγωγές, συσκευή & δεδομένα (make_blobs, 3 κλάσεις)
# ==============================================================================
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_np, y_np = make_blobs(n_samples=300, centers=3, cluster_std=1.2, random_state=42)
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_np, y_np, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train_np, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)


# ==============================================================================
# ΒΗΜΑ 2: Ορισμός αρχιτεκτονικής & εκπαίδευση
# ==============================================================================
class MulticlassMLP(nn.Module):
    def __init__(self, n_in=2, n_hidden=16, n_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_classes)
        )

    def forward(self, x):
        return self.net(x)

model = MulticlassMLP(n_in=2, n_hidden=16, n_classes=3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 60
for epoch in range(1, epochs + 1):
    model.train()
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        loss = criterion(model(batch_X), batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

print("Η εκπαίδευση ολοκληρώθηκε.")


# ==============================================================================
# ΒΗΜΑ 3: Αποθήκευση ΜΟΝΟ των βαρών (state_dict) στον δίσκο
# ==============================================================================
model_path = "blobs_mlp.pth"
torch.save(model.state_dict(), model_path)
print(f"Τα βάρη αποθηκεύτηκαν επιτυχώς στο αρχείο: {model_path}")

# (Προαιρετικά) Δες τα κλειδιά που περιέχει το state_dict
print("\nΠεριεχόμενα state_dict:")
for name, tensor in model.state_dict().items():
    print(f"  {name:15s} | σχήμα: {tuple(tensor.shape)}")
