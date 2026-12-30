# -*- coding: utf-8 -*-
"""3: Perceptron και πύλη XOR σε numpy"""

import numpy as np
import matplotlib.pyplot as plt

# Ορίζω σταθερό seed ώστε τα τυχαία αρχικά βάρη να είναι τα ίδια σε κάθε run.
np.random.seed(24)

# Δεδομένα εκπαίδευσης.
# Είσοδος.
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)
# dtype = data type. Τύπος δεδομένων που αποθηκεύει το κάθε στοιχείο του numpy array.
# float32 = Δεκαδικός αριθμός 32 bit. Ορίζει την ακρίβεια. 32 bit = μισή ακρίβεια από 64 bit,
# άρα ταχύτεροι υπολογισμοί.

# Έξοδος.
y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

# Sigmoid συνάρτηση ενεργοποίησης.
def sigmoid(z):
  return 1.0 / (1.0 + np.exp(-z))

# Η παράγωγος της sigmoid.
def sigmoid_derivative(y_hat):
  return y_hat * (1.0 - y_hat)

# Αρχικοποίηση βαρών και bias.
w = np.random.randn(2, 1) * 0.5 # np.random.randn: φτιάχνει τυχαίους αριθμούς από την κανονική κατανομή με μ=0, σ=1.
b = np.zeros((1, 1))

lr = 0.5 # Ρυθμός μάθησης: πόσο μεγάλο βήμα θα κάνουμε σε κάθε διόρθωση.
epochs = 2000 # Εποχές εκπαίδευσης.
N = X.shape[0] # Πλήθος δειγμάτων.

print(f"Αρχικά βάρη w:\n{w}\n")
print(f"Αρχικό bias b:\n{b}\n")

# Βρόχος εκπαίδευσης: forward pass -> loss -> backpropagation -> update.
for epoch in range(1, epochs+1):
  # Forward pass: z = x1*w1 + x2*w2 + b.
  z = X @ w + b
  y_hat = sigmoid(z)

  # Loss - MSE.
  loss = 1/2 * np.mean((y_hat - y) ** 2)

  # Backpropagation.
  # dL_dy_hat = dL/dy_hat.
  dL_dy_hat = (y_hat - y)/N

  # dy_hat/dz.
  dy_hat_dz = sigmoid_derivative(y_hat)

  # dL/dz = dL/dy_hat * dy_hat/dz
  dL_dz = dL_dy_hat * dy_hat_dz

  dw = X.T @ dL_dz
  db = np.sum(dL_dz, axis=0, keepdims=True)

  # Update.
  w -= lr * dw
  b -= lr * db

  if epoch == 1 or epoch % 400 == 0:
    print(f"Epoch {epoch:4d} | Loss: {loss:.6f}")

print("-"*50)
print(f"Τελικά βάρη w:\n{w}\n")
print(f"Τελικό bias b:\n{b}\n")

# Ένα τελικό πέρασμα με τα τελικά βάρη.
final_probs = sigmoid(X @ w + b)
final_preds = (final_probs >= 0.5).astype(int) # Κατώφλι 0.5.

for i in range(N):
  print(f"Είσοδος: {X[i].astype(int)} | "
        f"Στόχος: {int(y[i, 0])} | "
        f"Πιθανότητα: {final_probs[i, 0]:.4f} | "
        f"Πρόβλεψη: {final_preds[i, 0]}")

###### Οπτικοποίηση ######
print()
# Παίρνουμε τα τελικά βάρη και το bias ως απλούς αριθμούς.
w1 = w[0, 0]
w2 = w[1, 0]
b_val = b[0, 0]

# Υπολογισμός της ευθείας διαχωρισμού: w1*x1 + w2*x2 + b = 0 => x2 = -(w1*x1 + b) / w2.
x1_line = np.linspace(-0.2, 1.2, 100)
x2_line = -(w1 * x1_line + b_val) / w2

# Διαχωρισμός των σημείων ανάλογα με το label (0 ή 1).
class_0 = X[y[:, 0] == 0]
class_1 = X[y[:, 0] == 1]

plt.figure(figsize=(6, 6))

# Σχεδίαση των 4 σημείων.
plt.scatter(class_0[:, 0], class_0[:, 1], color='blue', s=120, edgecolors='black', label='Label 0')
plt.scatter(class_1[:, 0], class_1[:, 1], color='red', s=120, edgecolors='black', label='Label 1')

# Σχεδίαση της ευθείας διαχωρισμού.
plt.plot(x1_line, x2_line, color='green', linewidth=2, linestyle='--', label='Ευθεία διαχωρισμού (z = 0)')

# Διαμόρφωση γραφήματος.
plt.xlim(-0.2, 1.2)
plt.ylim(-0.2, 1.2)
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.title('Perceptron - Πύλη XOR')
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.show()

print("\nΠαρατηρώ ότι το απλό perceptron ΔΕΝ ΜΠΟΡΕΙ να διαχωρίσει τα σημεία της πύλης XOR.")
