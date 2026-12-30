# -*- coding: utf-8 -*-
"""4: MLP δύο επιπέδων και πύλη XOR σε numpy"""

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
], dtype=np.float32)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

def sigmoid(z):
  return 1.0 / (1.0 + np.exp(-z))

# Μας χρειάζεται για το backprop.
def sigmoid_derivative(a):
  return a * (1.0 - a)

n_in = 2      # 2 είσοδοι.
n_hidden = 4  # 4 κρυφοί νευρώνες.
n_out = 1     # 1 έξοδος.

# Βάρη επιπέδου 1: είσοδος -> κρυφό επίπεδο.
W1 = np.random.randn(n_in, n_hidden).astype(np.float32) * 0.5 # Ορίζω την ακρίβεια σε float32.
b1 = np.zeros((1, n_hidden), dtype=np.float32)

# Βάρη επιπέδου 2: κρυφό επίπεδο -> έξοδος.
W2 = np.random.randn(n_hidden, n_out).astype(np.float32) * 0.5 # Αυτή η συνάρτηση ΔΕΝ δέχεται όρισμα dtype. Γι' αυτό μετατρέπω σε float32 με το astype.
b2 = np.zeros((1, n_out), dtype=np.float32)

lr = 2
epochs = 5000
N = X.shape[0]

print(f"Σχήματα -> W1: {W1.shape}, b1: {b1.shape}, W2: {W2.shape}, b2: {b2.shape}")
print()

# Training loop: forward pass -> loss -> backprop -> update.
for epoch in range(1, epochs+1):
  # Forward pass.
  z1 = X @ W1 + b1
  a1 = sigmoid(z1)

  z2 = a1 @ W2 + b2
  y_hat = sigmoid(z2) # Η έξοδος του δικτύου.

  # Loss.
  loss = 0.5 * np.mean((y_hat - y) ** 2)

  # Backprop.
  # Διάδοση του σφάλματος στο 2ο επίπεδο.
  dL_dy = (y_hat - y) / N
  dz2 = dL_dy * sigmoid_derivative(y_hat)
  dW2 = a1.T @ dz2 # a1.T = ανάστροφος (transpose) πίνακας για να ταιριάζουν οι διαστάσεις.
  db2 = np.sum(dz2, axis=0, keepdims=True)

  # Διάδοση του σφάλματος στο 1ο επίπεδο.
  da1 = dz2 @ W2.T
  dz1 = da1 * sigmoid_derivative(a1)
  dW1 = X.T @ dz1
  db1 = np.sum(dz1, axis=0, keepdims=True)

  # Update.
  W2 -= lr * dW2
  b2 -= lr * db2
  W1 -= lr * dW1
  b1 -= lr * db1

  if epoch == 1 or epoch % 1000 == 0:
    print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss:.6f}")

print()
print("=== Αποτελέσματα για την πύλη XOR (MLP 2 επιπέδων) ===")
# Ένα τελευταίο forward pass με τις τελικές παραμέτρους.
a1_final = sigmoid(X @ W1 + b1)
final_probs = sigmoid(a1_final @ W2 + b2)
final_preds = (final_probs >= 0.5).astype(int)

print()
for i in range(N):
    print(f"Είσοδος: {X[i].astype(int)} | "
          f"Στόχος: {int(y[i, 0])} | "
          f"Πιθανότητα: {final_probs[i, 0]:.4f} | "
          f"Πρόβλεψη: {final_preds[i, 0]}")

###### Οπτικοποίηση ######
print()

# Φτιάχνουμε πλέγμα σημείων γιατί το όριο του MLP δεν είναι μία απλή ευθεία.
x1_vals = np.linspace(-0.2, 1.2, 100)
x2_vals = np.linspace(-0.2, 1.2, 100)
xx1, xx2 = np.meshgrid(x1_vals, x2_vals)
grid = np.c_[xx1.ravel(), xx2.ravel()].astype(np.float32)

# Forward pass σε όλο το πλέγμα με τα τελικά βάρη.
a1_grid = sigmoid(grid @ W1 + b1)
probs_grid = sigmoid(a1_grid @ W2 + b2).reshape(xx1.shape)

# Διαχωρισμός των σημείων ανάλογα με το label (0 ή 1).
class_0 = X[y[:, 0] == 0]
class_1 = X[y[:, 0] == 1]

plt.figure(figsize=(6, 6))

# Περιοχές απόφασης (απαλό μπλε για 0, απαλό κόκκινο για 1) και πράσινη διακεκομμένη γραμμή στο 0.5.
plt.contourf(xx1, xx2, probs_grid, levels=[0, 0.5, 1], colors=['blue', 'red'], alpha=0.15)
plt.contour(xx1, xx2, probs_grid, levels=[0.5], colors='green', linewidths=2, linestyles='--')
plt.plot([], [], color='green', linewidth=2, linestyle='--', label='Όριο απόφασης (0.5)')

# Σχεδίαση των 4 σημείων.
plt.scatter(class_0[:, 0], class_0[:, 1], color='blue', s=120, edgecolors='black', label='Label 0')
plt.scatter(class_1[:, 0], class_1[:, 1], color='red', s=120, edgecolors='black', label='Label 1')

# Διαμόρφωση γραφήματος.
plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.title('MLP - Πύλη XOR')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.show()
