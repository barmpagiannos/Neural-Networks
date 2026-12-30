# 12 - Το πρώτο CNN με PyTorch (MNIST)

## Περιγραφή
Εισαγωγή στα **Συνελικτικά Νευρωνικά Δίκτυα (CNNs)** με `PyTorch` και `torchvision` για την αναγνώριση χειρόγραφων ψηφίων (0-9) στο dataset **MNIST** (28x28 ασπρόμαυρες εικόνες).

## Αρχιτεκτονική & Υπερπαράμετροι
- **Μετασχηματισμός:** `transforms.ToTensor()` (`[0, 255] -> [0.0, 1.0]`, σχήμα `(1, 28, 28)`)
- **Feature Extractor (`SimpleCNN.features`):**
  - `Conv2d(1, 8, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2, 2)` (`28x28 -> 14x14`)
  - `Conv2d(8, 16, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2, 2)` (`14x14 -> 7x7`)
- **Classifier (`SimpleCNN.classifier`):** `Flatten -> Linear(16 * 7 * 7, 10)`
- **Loss & Optimizer:** `nn.CrossEntropyLoss()` και `Adam(lr=0.001)` για `3` εποχές (`batch_size = 64`)

## Εξαρτήσεις
- `torch`
- `torchvision`
- `matplotlib`

## Σημείωση Δεδομένων
Την πρώτη φορά που θα εκτελεστεί το script, το dataset **MNIST** κατεβαίνει αυτόματα στον φάκελο `data/` (αγνοείται από το `.gitignore`).

## Εκτέλεση
```bash
python 12_cnn_mnist.py
```

## Αναμενόμενη Έξοδος
- Σχήματα batch, εμφάνιση 5 δειγμάτων και δομή του μοντέλου
- `Train Loss` για τις 3 εποχές
- `Test Accuracy` στις 10.000 άγνωστες εικόνες
- Οπτικοποίηση 5 προβλέψεων (πράσινο για σωστή, κόκκινο για λανθασμένη)
