# -*- coding: utf-8 -*-
"""13: CNN στο FashionMNIST"""

# ==============================================================================
# ΒΗΜΑ 1: Εισαγωγές, συσκευή & seed
# ==============================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Ενεργή συσκευή:", device)

# Τα ονόματα των 10 κλάσεων του FashionMNIST
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


# ==============================================================================
# ΒΗΜΑ 2: Φόρτωση FashionMNIST με Compose (ToTensor + Normalize)
# ==============================================================================
transform = transforms.Compose([
    transforms.ToTensor(),              # [0, 255] -> [0.0, 1.0]
    transforms.Normalize((0.5,), (0.5,)) # [0.0, 1.0] -> [-1.0, 1.0]
])

train_data = datasets.FashionMNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.FashionMNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# Εμφάνιση 5 δειγμάτων από το train set
sample_images, sample_labels = next(iter(train_loader))
fig, axes = plt.subplots(1, 5, figsize=(11, 2.3))
for i in range(5):
    # Απο-κανονικοποίηση ([-1, 1] -> [0, 1]) μόνο για καθαρή εμφάνιση
    img = sample_images[i].squeeze() * 0.5 + 0.5
    axes[i].imshow(img, cmap="gray")
    axes[i].set_title(class_names[sample_labels[i].item()])
    axes[i].axis("off")
plt.tight_layout()
plt.show()


# ==============================================================================
# ΒΗΜΑ 3: Αρχιτεκτονική CNN με 16 -> 32 φίλτρα & Dropout
# ==============================================================================
class FashionCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # (batch, 1, 28, 28) -> (batch, 16, 28, 28) -> (batch, 16, 14, 14)
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # (batch, 16, 14, 14) -> (batch, 32, 14, 14) -> (batch, 32, 7, 7)
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                  # -> (batch, 32 * 7 * 7) = (batch, 1568)
            nn.Linear(32 * 7 * 7, 128),    # -> (batch, 128)
            nn.ReLU(),
            nn.Dropout(p=0.25),            # Προστασία από overfitting
            nn.Linear(128, 10)             # -> (batch, 10 logits)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = FashionCNN().to(device)
print("\nΔομή μοντέλου:\n", model)


# ==============================================================================
# ΒΗΜΑ 4: Loss Function & Optimizer
# ==============================================================================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 5
print("-" * 55)


# ==============================================================================
# ΒΗΜΑ 5: Βρόχος Εκπαίδευσης
# ==============================================================================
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
    print(f"Epoch {epoch}/{epochs} | Train Loss: {avg_loss:.4f}")


# ==============================================================================
# ΒΗΜΑ 6: Αξιολόγηση στο Test Set & συλλογή προβλέψεων για Confusion Matrix
# ==============================================================================
print("-" * 55)
model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        logits = model(batch_X)
        preds = torch.argmax(logits, dim=1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch_y.cpu().numpy())

all_preds = np.concatenate(all_preds)
all_labels = np.concatenate(all_labels)

test_acc = (all_preds == all_labels).mean()
print(f"Test Accuracy: {test_acc * 100:.2f}% ({(all_preds == all_labels).sum()}/{len(all_labels)})")


# ==============================================================================
# ΒΗΜΑ 7: Confusion Matrix (πού μπερδεύεται το μοντέλο;)
# ==============================================================================
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(9, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Confusion Matrix — FashionCNN (Test Set)")
plt.tight_layout()
plt.show()


# ==============================================================================
# ΒΗΜΑ 8: Εμφάνιση 5 τυχαίων προβλέψεων (με πράσινο = σωστό, κόκκινο = λάθος)
# ==============================================================================
test_images, test_labels = next(iter(test_loader))
with torch.no_grad():
    logits = model(test_images[:5].to(device))
    preds = torch.argmax(logits, dim=1).cpu()

fig, axes = plt.subplots(1, 5, figsize=(11, 2.5))
for i in range(5):
    img = test_images[i].squeeze() * 0.5 + 0.5
    axes[i].imshow(img, cmap="gray")
    is_ok = preds[i] == test_labels[i]
    color = "green" if is_ok else "red"
    axes[i].set_title(
        f"Πρ: {class_names[preds[i].item()]}\n(Στ: {class_names[test_labels[i].item()]})",
        color=color, fontsize=9
    )
    axes[i].axis("off")
plt.tight_layout()
plt.show()
