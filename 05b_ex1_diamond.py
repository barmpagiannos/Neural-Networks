# -*- coding: utf-8 -*-
"""Άσκηση 1: Διαχωρισμός Εσωτερικής Περιοχής (Διαμάντι)"""

import torch
import matplotlib.pyplot as plt

torch.manual_seed(42) # Κάνει ότι και το np.random.seed.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Ενεργή συσκευή: {device}\n")

# Δεδομένα εκπαίδευσης.
X = torch.tensor([
    [-1, -1],
    [-1,  0],
    [-1,  1],
    [ 0, -1],
    [ 0,  0],
    [ 0,  1],
    [ 1, -1],
    [ 1,  0],
    [ 1,  1],
], dtype=torch.float32, device=device) # torch.float32 το ίδιο με np.float32. Το device επιλέγει που θα αποθηκεύσει το tensor.

y = torch.tensor([
    [0],
    [1],
    [0],
    [1],
    [1],
    [1],
    [0],
    [1],
    [0],
], dtype=torch.float32, device=device)

plt.scatter(X[:, 0].cpu(), X[:, 1].cpu(), c=y.squeeze().cpu(), cmap="bwr")
plt.title("Δεδομένα Εκπαίδευσης")
plt.show()
print()

# 1.
# Στρώματα MLP.
n_in = 2
n_hidden = 4
n_out = 1

# Όταν requires_grad=True, το PyTorch καταγράφει κάθε πράξη πάνω σε αυτούς τους πίνακες
# ώστε στο loss.backward() να μπορεί να υπολογίσει αυτόματα το .grad για τον καθένα.
W1 = (torch.randn(n_in, n_hidden, device=device) * 0.5).requires_grad_(True)
b1 = torch.randn((1, n_hidden), device=device, requires_grad=True)

W2 = (torch.randn(n_hidden, n_out, device=device) * 0.5).requires_grad_(True)
b2 = torch.randn((1, n_out), device=device, requires_grad=True)

lr = 2
epochs = 4000
N = X.shape[0]

print(f"Σχήματα -> W1: {tuple(W1.shape)}, b1: {tuple(b1.shape)}, "
      f"W2: {tuple(W2.shape)}, b2: {tuple(b2.shape)}")
print()

# Training loop: forward pass -> loss -> autograd -> update.
for epoch in range(1, epochs+1):
  # Forward pass, όπως στη numpy.
  z1 = X @ W1 + b1
  a1 = torch.sigmoid(z1) # Η sigmoid είναι ενσωματωμένη στη βιβλιοθήκη torch.

  z2 = a1 @ W2 + b2
  y_hat = torch.sigmoid(z2)

  # Loss, όπως στη numpy.
  loss = 0.5 * torch.mean((y_hat - y) ** 2)

  # 2.
  if epoch == 1 or epoch % 500 == 0:
    print(f"Epoch {epoch:4d}/{epochs} | Loss = {loss.item():.4f}")

  # Backprop. Με μόνο μία εντολή! Η .backward() υπολογίζει αυτόματα τα grad των παραμέτρων.
  loss.backward() # Υπολογίζει αυτόματα όλες τις παραγώγους και τις αποθηκεύει στο .grad κάθε παραμέτρου.

  # Update.
  with torch.no_grad():
    for param in (W1, b1, W2, b2):
      param -= lr * param.grad
      param.grad.zero_()

print()

# Το τελικό forward pass.
with torch.no_grad():
  a1_final = torch.sigmoid(X @ W1 + b1)
  final_probs = torch.sigmoid(a1_final @ W2 + b2)
  final_preds = (final_probs >= 0.5).int() # Το .int() επιστρέφει το boolean ως ακέραιο.

accuracy = (final_preds == y.int()).float().mean().item()

# 3.
for i in range(N):
  print(f"Είσοδος: {X[i].int().tolist()} | "
  f"Στόχος: {int(y[i, 0].item())} | "
  f"Πιθανότητα: {final_probs[i, 0].item():.4f} | "
  f"Πρόβλεψη: {final_preds[i, 0].item()}")

# 4.
print(f"\nAccuracy: {accuracy * 100:.2f}%")

# 5.
print()
print("Το πρόβλημα είναι μη γραμμικά διαχωρίσιμο (φαίνεται στο σχήμα), οπότε δεν μπορεί να λυθεί με ένα απλό Perceptron.")
