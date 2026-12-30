# 13 - CNN στο FashionMNIST

## Περιγραφή
Βελτιωμένο **CNN** στο πιο απαιτητικό dataset **FashionMNIST** (10 κατηγορίες ενδυμάτων/υποδημάτων, 28x28 grayscale). Εισάγει σύνθετους μετασχηματισμούς (`transforms.Compose` με `Normalize`), βαθύτερο ταξινομητή με `Dropout` και ανάλυση σφαλμάτων μέσω **Confusion Matrix**.

## Αρχιτεκτονική & Υπερπαράμετροι
- **Μετασχηματισμοί:** `Compose([ToTensor(), Normalize((0.5,), (0.5,))])` (κλίμακα `[-1.0, 1.0]`)
- **Feature Extractor (`FashionCNN.features`):**
  - `Conv2d(1, 16, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2, 2)` (`28x28 -> 14x14`)
  - `Conv2d(16, 32, kernel_size=3, padding=1) -> ReLU -> MaxPool2d(2, 2)` (`14x14 -> 7x7`)
- **Classifier (`FashionCNN.classifier`):**
  - `Flatten -> Linear(32 * 7 * 7, 128) -> ReLU -> Dropout(0.25) -> Linear(128, 10)`
- **Loss & Optimizer:** `nn.CrossEntropyLoss()` και `Adam(lr=0.001)` για `5` εποχές (`batch_size = 64`)

## Εξαρτήσεις
- `torch`
- `torchvision`
- `numpy`
- `matplotlib`
- `scikit-learn`

## Σημείωση Δεδομένων
Την πρώτη φορά το **FashionMNIST** κατεβαίνει αυτόματα στον φάκελο `data/` (αγνοείται από το `.gitignore`).

## Εκτέλεση
```bash
python 13_cnn_fashion_mnist.py
```

## Αναμενόμενη Έξοδος
- Δείγμα 5 εικόνων (απο-κανονικοποιημένων για προβολή) και δομή μοντέλου
- `Train Loss` ανά εποχή και τελικό `Test Accuracy` στις 10.000 εικόνες ελέγχου
- Πίνακας σύγχυσης (**Confusion Matrix**) για ανάλυση των ζευγών κλάσεων που μπερδεύονται
- Οπτικοποίηση 5 προβλέψεων με χρωματική σήμανση (πράσινο/κόκκινο)
