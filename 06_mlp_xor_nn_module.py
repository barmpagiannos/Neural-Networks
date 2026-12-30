# -*- coding: utf-8 -*-
"""6: MLP με nn.Module και torch.optim.SGD για το XOR"""

import torch
import torch.nn as nn # Επίπεδα, συναρτήσεις απώλειας.

torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device =", device)
print()

# Είσοδος.
X = torch.tensor([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
], dtype=torch.float32, device=device)

# Έξοδος.
y = torch.tensor([
    [0],
    [1],
    [1],
    [0]
], dtype=torch.float32, device=device)

# Εδώ ορίζω την αρχιτεκτονική του νευρωνικού μου. Κληρονομεί από την nn.Module.
class simpleMLP(nn.Module):
  def __init__(self, n_in=2, n_hidden=4, n_out=1):
    super().__init__() # Καλώ την γονική __init__().

    # nn.Linear(a,b) φτιάχνει αυτόματα βάρη W σχήματος (a,b) και bias b.
    # Θέτει required_grad=True από προεπιλογή.
    self.hidden = nn.Linear(n_in, n_hidden) # Τα βάρη και το bias του κρυφού επιπέδου.
    self.output = nn.Linear(n_hidden, n_out) # Τα βάρη και το bias της εξόδου.

    # Συνάρτηση ενεργοποίησης sigmoid.
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    # Εδώ περιγράφουμε το forward pass.
    x = self.hidden(x) # Ισοδύναμο με x @ W1 + b1.
    x = self.sigmoid(x) # το x περνάει από την συνάρτηση ενεργοποίησης.
    x = self.output(x) # Ισοδύναμο με x @ W2 + b2.
    x = self.sigmoid(x) # τελική πιθανότητα στο (0, 1).
    return x

# Δημιουργία του μοντέλου και μεταφορά του στην ενεργή συσκευή.
model = simpleMLP(n_in=2, n_hidden=4, n_out=1).to(device)

# Ορισμός loss function και optimizer. Έτοιμοι υλοποιημένοι.
criterion = nn.MSELoss()

# SGD: του δίνουμε όλες τις παραμέτρους του μοντέλου με model.parameters()
# καθώς και το learning rate.
lr = 2.0
optimizer = torch.optim.SGD(model.parameters(), lr=lr)

epochs = 2000

# Βρόχος εκπαίδευσης. Κλασικό μοτίβο.
for epoch in range(1, epochs + 1):
  # Forward pass. Καλώντας το model(X) τρέχει αυτόματα η μέθοδος forward().
  y_hat = model(X)

  # Loss.
  loss = criterion(y_hat, y)

  # (Μηδενισμός παλιών κλίσεων).
  optimizer.zero_grad()

  # Backpropagation.
  loss.backward()

  # Update.
  optimizer.step()

  if epoch == 1 or epoch % 500 == 0:
    print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss:.6f}")

# Βάζουμε το μοντέλο σε κατάσταση αξιολόγησης.
model.eval()
print()
with torch.no_grad():
  final_probs = model(X) # Τελικό forward pass με τα ενημερωμένα βάρη.
  final_preds = (final_probs >= 0.5).int()

  for i in range(X.shape[0]):
    print(f"Είσοδος: {X[i].int().tolist()} | "
          f"Στόχος: {int(y[i,0].item())} | "
          f"Πιθανότητα: {final_probs[i,0].item():.4f} | "
          f"Πρόβλεψη: {final_preds[i,0].item()}")

  accuracy = ((final_preds == y).int()).float().mean().item()
  print(f"\nAccuracy: {accuracy * 100:.2f}%")
