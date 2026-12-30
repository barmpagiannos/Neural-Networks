# -*- coding: utf-8 -*-
"""11: Παλινδρόμηση (Regression) & Κανονικοποίηση"""

# ==============================================================================
# ΒΗΜΑ 1: Εισαγωγές, seed & συσκευή
# ==============================================================================
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Ενεργή συσκευή:", device)


# ==============================================================================
# ΒΗΜΑ 2: Συνθετικό dataset σπιτιών (1.000 σπίτια, 4 χαρακτηριστικά)
# ==============================================================================
N = 1000
sqm = np.random.uniform(45, 220, size=N)          # Τετραγωνικά μέτρα (m²)
bedrooms = np.random.randint(1, 6, size=N)        # Αριθμός υπνοδωματίων (1-5)
age = np.random.uniform(0, 50, size=N)            # Ηλικία κτιρίου (έτη)
dist_center = np.random.uniform(0.5, 20, size=N)  # Απόσταση από το κέντρο (km)

# Πίνακας χαρακτηριστικών X: σχήμα (1000, 4)
X_np = np.column_stack([sqm, bedrooms, age, dist_center])

# Τιμή σπιτιού σε ΧΙΛΙΑΔΕΣ € (μη γραμμική σχέση + λίγος θόρυβος)
noise = np.random.normal(0, 18, size=N)
y_np = (
    2.4 * sqm
    + 18.0 * bedrooms
    - 1.6 * age
    - 6.5 * dist_center
    + 0.008 * (sqm ** 1.5)
    + 40.0
    + noise
)

print(f"Σχήμα X: {X_np.shape} | Τιμές σπιτιών από {y_np.min():.0f}k€ έως {y_np.max():.0f}k€")


# ==============================================================================
# ΒΗΜΑ 3: Train/Test Split & StandardScaler (ΧΩΡΙΣ data leakage!)
# ==============================================================================
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_np, y_np, test_size=0.2, random_state=42
)

# Υπολογίζουμε mean/std ΜΟΝΟ πάνω στα δεδομένα εκπαίδευσης
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_np)
X_test_scaled = scaler.transform(X_test_np)

# Μετατροπή σε PyTorch Tensors (το y έχει σχήμα (N, 1) και τύπο float32)
X_train = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(1)

X_test = torch.tensor(X_test_scaled, dtype=torch.float32, device=device)
y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)


# ==============================================================================
# ΒΗΜΑ 4: Μοντέλο MLP με BatchNorm1d & γραμμική έξοδο
# ==============================================================================
class HousePriceMLP(nn.Module):
    def __init__(self, n_in=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 64),
            nn.BatchNorm1d(64),     # Κανονικοποίηση ενεργοποιήσεων
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1)        # Συνεχής τιμή (ΧΩΡΙΣ ενεργοποίηση!)
        )

    def forward(self, x):
        return self.net(x)

model = HousePriceMLP(n_in=4).to(device)
print("\nΔομή μοντέλου:\n", model)


# ==============================================================================
# ΒΗΜΑ 5: MSELoss & Adam με weight_decay (L2 regularization)
# ==============================================================================
criterion = nn.MSELoss()

# Το weight_decay προσθέτει ποινή L2 στα βάρη για αποφυγή overfitting
optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)

epochs = 120
train_losses = []
print("-" * 55)


# ==============================================================================
# ΒΗΜΑ 6: Βρόχος Εκπαίδευσης
# ==============================================================================
for epoch in range(1, epochs + 1):
    model.train()  # Ενεργό το BatchNorm (υπολογίζει μέσο/διακύμανση ανά batch)
    running_loss = 0.0

    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)

        preds = model(batch_X)
        loss = criterion(preds, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    if epoch == 1 or epoch % 20 == 0:
        print(f"Epoch {epoch:3d}/{epochs} | Train MSE: {avg_loss:.2f} | Train RMSE: {np.sqrt(avg_loss):.2f}k€")


# ==============================================================================
# ΒΗΜΑ 7: Αξιολόγηση στο Test Set (MAE, RMSE, R²)
# ==============================================================================
print("-" * 55)
model.eval()  # Το BatchNorm χρησιμοποιεί πλέον τις συσσωρευμένες τιμές του train
with torch.no_grad():
    test_preds = model(X_test)
    test_mse = criterion(test_preds, y_test).item()
    test_rmse = np.sqrt(test_mse)

y_test_cpu = y_test.cpu().numpy().ravel()
y_pred_cpu = test_preds.cpu().numpy().ravel()

mae = mean_absolute_error(y_test_cpu, y_pred_cpu)
r2 = r2_score(y_test_cpu, y_pred_cpu)

print(f"Test RMSE : {test_rmse:.2f}k€")
print(f"Test MAE  : {mae:.2f}k€  (μέσο απόλυτο σφάλμα πρόβλεψης)")
print(f"Test R²   : {r2:.4f}    (1.0 = τέλεια πρόβλεψη)")


# ==============================================================================
# ΒΗΜΑ 8: Πρόβλεψη σε ένα νέο σπίτι (με χρήση του ΙΔΙΟΥ scaler!)
# ==============================================================================
# Π.χ. σπίτι 120 m², 3 υπνοδωμάτια, 10 ετών, 3.5 km από το κέντρο
new_house_raw = np.array([[120, 3, 10, 3.5]])
new_house_scaled = scaler.transform(new_house_raw)
new_house_tensor = torch.tensor(new_house_scaled, dtype=torch.float32, device=device)

with torch.no_grad():
    predicted_price = model(new_house_tensor).item()

print(f"\nΝέο σπίτι (120m², 3 υπν., 10 ετών, 3.5km) -> Εκτιμώμενη τιμή: {predicted_price:.1f}k€")


# ==============================================================================
# ΒΗΜΑ 9: Οπτικοποίηση (Πραγματικές vs Προβλεπόμενες Τιμές)
# ==============================================================================
plt.figure(figsize=(6, 6))
plt.scatter(y_test_cpu, y_pred_cpu, alpha=0.6, edgecolors="k")

# Η διαγώνιος y = x αντιπροσωπεύει την τέλεια πρόβλεψη
min_val = min(y_test_cpu.min(), y_pred_cpu.min())
max_val = max(y_test_cpu.max(), y_pred_cpu.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Τέλεια πρόβλεψη")

plt.xlabel("Πραγματική Τιμή (k€)")
plt.ylabel("Προβλεπόμενη Τιμή (k€)")
plt.title(f"Παλινδρόμηση Τιμών Σπιτιών (R² = {r2:.3f})")
plt.legend()
plt.show()
