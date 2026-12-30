# 10 - Αποθήκευση Βαρών & Inference

## Περιγραφή
Εκπαίδευση του πολυκλασικού μοντέλου `MulticlassMLP` στο dataset `make_blobs` (3 κλάσεις) και αποθήκευση μόνο των εκπαιδευμένων παραμέτρων του (`state_dict`) στον δίσκο με τη συνάρτηση `torch.save`, καθώς και προβολή των κλειδιών και σχημάτων που περιέχει το `state_dict`.

## Βασικές Έννοιες
- **Αρχιτεκτονική (`MulticlassMLP`):** `2 -> 16 (ReLU) -> 16 (ReLU) -> 3`
- **Εκπαίδευση:** `CrossEntropyLoss`, `Adam(lr=0.01)`, `batch_size=32`, `epochs=60`
- **Αποθήκευση:** `torch.save(model.state_dict(), "blobs_mlp.pth")`
- **Επιθεώρηση `state_dict`:** Εκτύπωση ονόματος και `shape` για κάθε πίνακα βαρών/bias

## Εξαρτήσεις
- `torch`
- `scikit-learn`

## Εκτέλεση
```bash
python 10_save_weights_inference.py
```

## Αναμενόμενη Έξοδος
- Επιβεβαίωση ολοκλήρωσης εκπαίδευσης
- Δημιουργία του αρχείου `blobs_mlp.pth` στον τρέχοντα φάκελο (αγνοείται από το `.gitignore`)
- Λίστα περιεχομένων (`keys` και `shapes`) του `state_dict`
