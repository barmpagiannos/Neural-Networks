# 07 - Το σύγχρονο pipeline (make_moons)

## Περιγραφή
Πλήρες σύγχρονο pipeline εκπαίδευσης και αξιολόγησης σε `PyTorch` πάνω στο μη γραμμικό συνθετικό dataset `make_moons` (200 σημεία). Περιλαμβάνει διαχωρισμό Train/Test, mini-batches με `TensorDataset`/`DataLoader`, `nn.Sequential` με `ReLU`, `BCEWithLogitsLoss`, `Adam` και οπτικοποίηση ορίου απόφασης.

## Βασικές Έννοιες
- **Δεδομένα:** `make_moons(n_samples=200, noise=0.15, random_state=42)` με split `80/20`
- **Batching:** `TensorDataset` και `DataLoader(batch_size=32, shuffle=True)`
- **Αρχιτεκτονική (`MoonsMLP`):** `2 -> 16 (ReLU) -> 16 (ReLU) -> 1` (ωμό logit χωρίς τελική `Sigmoid`)
- **Loss & Optimizer:** `nn.BCEWithLogitsLoss()` και `torch.optim.Adam(lr=0.01)` για `100` εποχές
- **Οπτικοποίηση:** Scatter plots δεδομένων και `contourf`/`contour` για την καμπύλη πιθανότητας `0.5`

## Σημείωση Εκτέλεσης
Κατά την αξιολόγηση (`test_logits = model(X_test)`), τα `X_test` και `y_test` παραμένουν σε CPU. Σε σύστημα με ενεργή GPU (`cuda`), θα χρειαστεί μεταφορά με `.to(device)`.

## Εξαρτήσεις
- `torch`
- `numpy`
- `matplotlib`
- `scikit-learn`

## Εκτέλεση
```bash
python 07_modern_pipeline_moons.py
```

## Αναμενόμενη Έξοδος
- Εμφάνιση της δομής του μοντέλου και του `Train Loss` ανά 20 εποχές
- `Test Accuracy` στα 40 άγνωστα σημεία
- Γραφήματα δεδομένων και ορίου απόφασης Train/Test
