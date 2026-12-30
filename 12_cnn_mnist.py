# -*- coding: utf-8 -*-
"""12: Το πρώτο CNN με PyTorch (MNIST)"""

# ==============================================================================
# ΒΗΜΑ 1: Εισαγωγές, συσκευή & seed
# ==============================================================================
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Ενεργή συσκευή:", device)


# ==============================================================================
# ΒΗΜΑ 2: Φόρτωση του dataset MNIST & DataLoaders
# ==============================================================================
# Το ToTensor() μετατρέπει την εικόνα σε PyTorch tensor σχήματος (1, 28, 28)
# και κανονικοποιεί τα pixels από [0, 255] σε [0.0, 1.0]
transform = transforms.ToTensor()

train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# Δες πώς είναι ένα batch εικόνων και εμφάνισε 5 δείγματα
sample_images, sample_labels = next(iter(train_loader))
print(f"Σχήμα ενός batch εικόνων: {tuple(sample_images.shape)}  (batch, channels, H, W)")
print(f"Σχήμα ενός batch ετικετών: {tuple(sample_labels.shape)}")

fig, axes = plt.subplots(1, 5, figsize=(10, 2))
for i in range(5):
    axes[i].imshow(sample_images[i].squeeze(), cmap="gray")
    axes[i].set_title(f"Ψηφίο: {sample_labels[i].item()}")
    axes[i].axis("off")
plt.tight_layout()
plt.show()


# ==============================================================================
# ΒΗΜΑ 3: Αρχιτεκτονική του απλού CNN
# ==============================================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # Μέρος 1: Εξαγωγή χαρακτηριστικών (Feature Extractor)
        self.features = nn.Sequential(
            # Είσοδος: (batch, 1, 28, 28)
            nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1),
            # -> (batch, 8, 28, 28)  (8 φίλτρα, το padding=1 κρατάει το μέγεθος 28x28)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # -> (batch, 8, 14, 14)  (υποδιπλασιασμός ύψους & πλάτους)

            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1),
            # -> (batch, 16, 14, 14)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # -> (batch, 16, 7, 7)
        )

        # Μέρος 2: Ταξινομητής (Classifier)
        self.classifier = nn.Sequential(
            nn.Flatten(),              # -> (batch, 16 * 7 * 7) = (batch, 784)
            nn.Linear(16 * 7 * 7, 10)  # -> (batch, 10)  (10 logits για τα ψηφία 0-9)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = SimpleCNN().to(device)
print("\nΔομή μοντέλου:\n", model)


# ==============================================================================
# ΒΗΜΑ 4: Loss Function & Optimizer (ίδια με το Μάθημα 7!)
# ==============================================================================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 3
print("-" * 55)


# ==============================================================================
# ΒΗΜΑ 5: Βρόχος Εκπαίδευσης (ακριβώς το ίδιο μοτίβο με τα MLPs!)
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
# ΒΗΜΑ 6: Αξιολόγηση στο Test Set (10.000 άγνωστες εικόνες)
# ==============================================================================
print("-" * 55)
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        logits = model(batch_X)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

print(f"Test Accuracy: {100 * correct / total:.2f}% ({correct}/{total})")


# ==============================================================================
# ΒΗΜΑ 7: Οπτική επιβεβαίωση με 5 προβλέψεις από το Test Set
# ==============================================================================
test_images, test_labels = next(iter(test_loader))
with torch.no_grad():
    logits = model(test_images[:5].to(device))
    preds = torch.argmax(logits, dim=1).cpu()

fig, axes = plt.subplots(1, 5, figsize=(10, 2.2))
for i in range(5):
    axes[i].imshow(test_images[i].squeeze(), cmap="gray")
    color = "green" if preds[i] == test_labels[i] else "red"
    axes[i].set_title(f"Πρόβλεψη: {preds[i].item()}\n(Στόχος: {test_labels[i].item()})", color=color)
    axes[i].axis("off")
plt.tight_layout()
plt.show()
