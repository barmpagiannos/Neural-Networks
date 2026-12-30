# 08 - Dropout & Early Stopping

## Περιγραφή
Αντιμετώπιση του φαινομένου **overfitting** σε ένα μεγάλο MLP (`2 -> 64 -> 64 -> 1`) πάνω σε δεδομένα `make_moons` με υψηλό θόρυβο (`noise=0.35`). Συνδυάζει τις τεχνικές **Dropout** και **Early Stopping** με αποθήκευση αντιγράφου των καλύτερων βαρών (`copy.deepcopy(model.state_dict())`).

## Βασικές Έννοιες
- **Δεδομένα:** `make_moons(n_samples=160, noise=0.35, random_state=42)` με split `60%` Train / `40%` Validation
- **Αρχιτεκτονική (`RegularizedMLP`):** `2 -> 64 (ReLU + Dropout 0.3) -> 64 (ReLU + Dropout 0.3) -> 1`
- **Early Stopping:** Παρακολούθηση του `val_loss` με `patience = 30` και `max_epochs = 500`
- **Επαναφορά μοντέλου:** Φόρτωση των `best_weights` με `model.load_state_dict(best_weights)` πριν την τελική αξιολόγηση
- **Οπτικοποίηση:** Καμπύλες `Train Loss` vs `Validation Loss` (με κατακόρυφη γραμμή στην καλύτερη εποχή) και όριο απόφασης

## Σημείωση Εκτέλεσης
Στο αρχικό `scatter plot` των `X_train`/`y_train`, αν εκτελεστεί σε GPU (`cuda`), η `matplotlib` θα απαιτήσει `.cpu()` πριν τη σχεδίαση.

## Εξαρτήσεις
- `torch`
- `numpy`
- `matplotlib`
- `scikit-learn`

## Εκτέλεση
```bash
python 08_dropout_early_stopping.py
```

## Αναμενόμενη Έξοδος
- Εξέλιξη `Train Loss` και `Val Loss` ανά 20 εποχές
- Μήνυμα τερματισμού Early Stopping με την καλύτερη εποχή και `Validation Accuracy`
- Γραφήματα καμπυλών σφάλματος και ορίου απόφασης
