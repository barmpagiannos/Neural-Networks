import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Δεδομένα (32 σημεία σε 2 ομόκεντρους κύκλους)
X = [
    # Εσωτερικός κύκλος (κλάση 1)
    [ 0.50,  0.00], [ 0.46,  0.19], [ 0.35,  0.35], [ 0.19,  0.46],
    [ 0.00,  0.50], [-0.19,  0.46], [-0.35,  0.35], [-0.46,  0.19],
    [-0.50,  0.00], [-0.46, -0.19], [-0.35, -0.35], [-0.19, -0.46],
    [ 0.00, -0.50], [ 0.19, -0.46], [ 0.35, -0.35], [ 0.46, -0.19],

    # Εξωτερικός κύκλος (κλάση 0)
    [ 1.50,  0.00], [ 1.39,  0.57], [ 1.06,  1.06], [ 0.57,  1.39],
    [ 0.00,  1.50], [-0.57,  1.39], [-1.06,  1.06], [-1.39,  0.57],
    [-1.50,  0.00], [-1.39, -0.57], [-1.06, -1.06], [-0.57, -1.39],
    [ 0.00, -1.50], [ 0.57, -1.39], [ 1.06, -1.06], [ 1.39, -0.57],
]

y = [
    # Εσωτερικός κύκλος
    [1], [1], [1], [1],
    [1], [1], [1], [1],
    [1], [1], [1], [1],
    [1], [1], [1], [1],

    # Εξωτερικός κύκλος
    [0], [0], [0], [0],
    [0], [0], [0], [0],
    [0], [0], [0], [0],
    [0], [0], [0], [0],
]

# 1. Οπτικοποίηση δεδομένων (scatter plot)
X_np = np.array(X)
y_np = np.array(y).ravel()

plt.figure(figsize=(5.5, 5.5))
plt.scatter(X_np[y_np == 1, 0], X_np[y_np == 1, 1], color="#e74c3c", edgecolors="k", s=70, label="Κλάση 1 (Εσωτερικός)")
plt.scatter(X_np[y_np == 0, 0], X_np[y_np == 0, 1], color="#3498db", edgecolors="k", s=70, label="Κλάση 0 (Εξωτερικός)")
plt.title("Ομόκεντροι Κύκλοι (32 σημεία)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.axis("equal")
plt.grid(alpha=0.3)
plt.legend()
plt.show()

# Μετατροπή σε PyTorch Tensors
X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
y_tensor = torch.tensor(y, dtype=torch.float32, device=device)


# 2. Αρχιτεκτονική MLP: 2 -> 8 (Tanh) -> 1 (Sigmoid)
class RingMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 8)
        self.act = nn.Tanh()
        self.output = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.act(self.hidden(x))
        x = self.sigmoid(self.output(x))
        return x

model = RingMLP().to(device)

# BCELoss (αφού το μοντέλο βγάζει ήδη πιθανότητα από Sigmoid) & SGD
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
epochs = 1500


# 3. Εκπαίδευση & παρακολούθηση του Loss
for epoch in range(1, epochs + 1):
    model.train()
    y_hat = model(X_tensor)
    loss = criterion(y_hat, y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch == 1 or epoch % 300 == 0:
        print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss.item():.6f}")


# 4. Αξιολόγηση (Accuracy στα 32 σημεία)
model.eval()
with torch.no_grad():
    probs = model(X_tensor)
    preds = (probs >= 0.5).float()
    accuracy = (preds == y_tensor).float().mean().item()

print(f"\nΤελικό Accuracy (σε {len(X_tensor)} σημεία): {accuracy * 100:.2f}%")