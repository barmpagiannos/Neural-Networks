# -*- coding: utf-8 -*-
"""5: MLP με PyTorch και Autograd (XOR)"""

import torch
import matplotlib.pyplot as plt

torch.manual_seed(42) # Κάνει ότι και το np.random.seed.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Ενεργή συσκευή: {device}")

# Δεδομένα εκπαίδευσης.
X = torch.tensor([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
], dtype=torch.float32, device=device) # torch.float32 το ίδιο με np.float32. Το device επιλέγει που θα αποθηκεύσει το tensor.

y = torch.tensor([
    [0],
    [1],
    [1],
    [0]
], dtype=torch.float32, device=device)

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
epochs = 5000
N = X.shape[0]

print(f"\nΣχήματα -> W1: {tuple(W1.shape)}, b1: {tuple(b1.shape)}, "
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

  # Backprop. Με μόνο μία εντολή! Η .backward() υπολογίζει αυτόματα τα grad των παραμέτρων.
  loss.backward() # Υπολογίζει αυτόματα όλες τις παραγώγους και τις αποθηκεύει στο .grad κάθε παραμέτρου.

  # Update.
  with torch.no_grad():
    for param in (W1, b1, W2, b2):
      param -= lr * param.grad
      param.grad.zero_()

print("=== Αποτελέσματα για την πύλη XOR (PyTorch Autograd) ===")
print()

# Το τελικό forward pass.
with torch.no_grad():
  a1_final = torch.sigmoid(X @ W1 + b1)
  final_probs = torch.sigmoid(a1_final @ W2 + b2)
  final_preds = (final_probs >= 0.5).int() # Το .int() επιστρέφει το boolean ως ακέραιο.

  for i in range(N):
    print(f"Είσοδος: {X[i].int().tolist()} | "
    f"Στόχος: {int(y[i, 0].item())} | "
    f"Πιθανότητα: {final_probs[i, 0].item():.4f} | "
    f"Πρόβλεψη: {final_preds[i, 0].item()}")

###### Οπτικοποίηση ######
print()

# Φτιάχνουμε πλέγμα σημείων γιατί το όριο του MLP δεν είναι μία απλή ευθεία.
x1_vals = torch.linspace(-0.2, 1.2, 100)
x2_vals = torch.linspace(-0.2, 1.2, 100)
xx1, xx2 = torch.meshgrid(x1_vals, x2_vals, indexing='xy')
grid = torch.stack([xx1.ravel(), xx2.ravel()], dim=1).to(device)

# Forward pass σε όλο το πλέγμα με τα τελικά βάρη (χωρίς autograd).
with torch.no_grad():
  a1_grid = torch.sigmoid(grid @ W1 + b1)
  probs_grid = torch.sigmoid(a1_grid @ W2 + b2).reshape(xx1.shape)

# Μεταφορά σε CPU + NumPy για τη matplotlib.
xx1_np = xx1.numpy()
xx2_np = xx2.numpy()
probs_np = probs_grid.cpu().numpy()
X_np = X.cpu().numpy()
y_np = y.cpu().numpy()

# Διαχωρισμός των σημείων ανάλογα με το label (0 ή 1).
class_0 = X_np[y_np[:, 0] == 0]
class_1 = X_np[y_np[:, 0] == 1]

plt.figure(figsize=(6, 6))

# Περιοχές απόφασης (απαλό μπλε για 0, απαλό κόκκινο για 1) και πράσινη διακεκομμένη γραμμή στο 0.5.
plt.contourf(xx1_np, xx2_np, probs_np, levels=[0, 0.5, 1], colors=['blue', 'red'], alpha=0.15)
plt.contour(xx1_np, xx2_np, probs_np, levels=[0.5], colors='green', linewidths=2, linestyles='--')
plt.plot([], [], color='green', linewidth=2, linestyle='--', label='Όριο απόφασης (0.5)')

# Σχεδίαση των 4 σημείων.
plt.scatter(class_0[:, 0], class_0[:, 1], color='blue', s=120, edgecolors='black', label='Label 0')
plt.scatter(class_1[:, 0], class_1[:, 1], color='red', s=120, edgecolors='black', label='Label 1')

# Διαμόρφωση γραφήματος.
plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.title('MLP (PyTorch) - Πύλη XOR')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.show()
