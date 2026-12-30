# 09 - Πολυκλασική Ταξινόμηση με CrossEntropyLoss

## Περιγραφή
Επέκταση του PyTorch pipeline σε **πολυκλασική ταξινόμηση** (3 κλάσεις) πάνω στο συνθετικό dataset `make_blobs`. Παρουσιάζει τις απαραίτητες προσαρμογές στον τύπο/σχήμα των ετικετών, στον αριθμό εξόδων του δικτύου και στη χρήση `CrossEntropyLoss`, `softmax` και `argmax`.

## Βασικές Έννοιες
- **Δεδομένα:** `make_blobs(n_samples=300, centers=3, cluster_std=1.2, random_state=42)` με split `80/20`
- **Ετικέτες `y`:** Τύπος `torch.long` (ακέραιος 64-bit) και σχήμα `(N,)` (χωρίς `unsqueeze(1)`)
- **Αρχιτεκτονική (`MulticlassMLP`):** `2 -> 16 (ReLU) -> 16 (ReLU) -> 3` ωμά logits (χωρίς `Softmax`)
- **Loss & Optimizer:** `nn.CrossEntropyLoss()` και `torch.optim.Adam(lr=0.01)` για `60` εποχές
- **Αξιολόγηση:** `torch.softmax(logits, dim=1)` για πιθανότητες και `torch.argmax(logits, dim=1)` για επιλογή κλάσης

## Εξαρτήσεις
- `torch`
- `numpy`
- `matplotlib`
- `scikit-learn`

## Εκτέλεση
```bash
python 09_multiclass_crossentropy.py
```

## Αναμενόμενη Έξοδος
- Δομή μοντέλου και `Train Loss` ανά 15 εποχές
- `Test Accuracy` στα 60 άγνωστα σημεία και δείγμα πρώτων 5 προβλέψεων με πιθανότητες ανά κλάση
- Γράφημα περιοχών απόφασης για τις 3 κλάσεις
