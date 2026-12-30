# Νευρωνικά Δίκτυα (Neural Networks)

Συλλογή αυτοτελών προγραμμάτων και ασκήσεων Python για την εκμάθηση Νευρωνικών Δικτύων από το μηδέν με `NumPy` έως τα Συνελικτικά Νευρωνικά Δίκτυα (CNNs) με `PyTorch` και `torchvision`.

---

## Περιεχόμενα

| # | Ενότητα | Ετικέτα / Εκφώνηση | Κώδικας |
| :--- | :--- | :---: | :---: |
| 01 | **1:** Perceptron και πύλη AND σε `numpy` | [01_perceptron_and.md](01_perceptron_and.md) | [01_perceptron_and.py](01_perceptron_and.py) |
| 02 | **2:** Perceptron και πύλη OR σε `numpy` | [02_perceptron_or.md](02_perceptron_or.md) | [02_perceptron_or.py](02_perceptron_or.py) |
| 03 | **3:** Perceptron και πύλη XOR σε `numpy` | [03_perceptron_xor.md](03_perceptron_xor.md) | [03_perceptron_xor.py](03_perceptron_xor.py) |
| 04 | **4:** MLP δύο επιπέδων και πύλη XOR σε `numpy` | [04_mlp_xor_numpy.md](04_mlp_xor_numpy.md) | [04_mlp_xor_numpy.py](04_mlp_xor_numpy.py) |
| 05 | **5:** MLP με PyTorch και Autograd (XOR) | [05_mlp_xor_autograd.md](05_mlp_xor_autograd.md) | [05_mlp_xor_autograd.py](05_mlp_xor_autograd.py) |
| 05b | **Άσκηση 1:** Διαχωρισμός Εσωτερικής Περιοχής (Διαμάντι) | [05b_ex1_diamond.md](05b_ex1_diamond.md) | [05b_ex1_diamond.py](05b_ex1_diamond.py) |
| 06 | **6:** MLP με `nn.Module` και `torch.optim.SGD` για το XOR | [06_mlp_xor_nn_module.md](06_mlp_xor_nn_module.md) | [06_mlp_xor_nn_module.py](06_mlp_xor_nn_module.py) |
| 06b | **Άσκηση 2:** Ομόκεντροι Κύκλοι (Δακτύλιος) | [06b_ex2_circles.md](06b_ex2_circles.md) | [06b_ex2_circles.py](06b_ex2_circles.py) |
| 07 | **7:** Το σύγχρονο pipeline (`DataLoader`, `BCEWithLogitsLoss`, `Adam`, `make_moons`) | [07_modern_pipeline_moons.md](07_modern_pipeline_moons.md) | [07_modern_pipeline_moons.py](07_modern_pipeline_moons.py) |
| 07b | **Άσκηση 3:** Ταξινόμηση Ομόκεντρων Κύκλων με Mini-Batches (`make_circles`) | [07b_ex3_make_circles.md](07b_ex3_make_circles.md) | [07b_ex3_make_circles.py](07b_ex3_make_circles.py) |
| 08 | **8:** Dropout & Early Stopping | [08_dropout_early_stopping.md](08_dropout_early_stopping.md) | [08_dropout_early_stopping.py](08_dropout_early_stopping.py) |
| 09 | **9:** Πολυκλασική Ταξινόμηση με `CrossEntropyLoss` (`make_blobs`) | [09_multiclass_crossentropy.md](09_multiclass_crossentropy.md) | [09_multiclass_crossentropy.py](09_multiclass_crossentropy.py) |
| 10 | **10:** Αποθήκευση Βαρών (`state_dict`) & Inference | [10_save_weights_inference.md](10_save_weights_inference.md) | [10_save_weights_inference.py](10_save_weights_inference.py) |
| 11 | **11:** Παλινδρόμηση (Regression) & Κανονικοποίηση (`StandardScaler`, `BatchNorm1d`) | [11_regression_standardscaler.md](11_regression_standardscaler.md) | [11_regression_standardscaler.py](11_regression_standardscaler.py) |
| 12 | **12:** Το πρώτο CNN με PyTorch (`MNIST`) | [12_cnn_mnist.md](12_cnn_mnist.md) | [12_cnn_mnist.py](12_cnn_mnist.py) |
| 13 | **13:** CNN στο `FashionMNIST` (με `Normalize`, `Dropout` & Confusion Matrix) | [13_cnn_fashion_mnist.md](13_cnn_fashion_mnist.md) | [13_cnn_fashion_mnist.py](13_cnn_fashion_mnist.py) |

---

## Εγκατάσταση & Εκτέλεση

1. Δημιουργία και ενεργοποίηση εικονικού περιβάλλοντος (προαιρετικό αλλά προτεινόμενο):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Εγκατάσταση εξαρτήσεων από το [requirements.txt](requirements.txt):

```bash
pip install -r requirements.txt
```

3. Εκτέλεση οποιουδήποτε μαθήματος ή άσκησης:

```bash
python 01_perceptron_and.py
```

---

## Αρχεία Έργου

- `requirements.txt` — Απαραίτητες βιβλιοθήκες (`numpy`, `matplotlib`, `scikit-learn`, `torch`, `torchvision`).
- `.gitignore` — Αγνοεί το εικονικό περιβάλλον (`.venv/`), τα cache αρχεία Python (`__pycache__/`), τα κατεβασμένα datasets (`data/`) και τα αποθηκευμένα βάρη μοντέλων (`*.pth`, `*.pt`).
- `neural_networks.py` — Το αρχικό ενοποιημένο αρχείο που προέκυψε από το Google Colab.

## Σημειώσεις

- Στην ενότητα **10** δημιουργείται το αρχείο βαρών `blobs_mlp.pth`.
- Στις ενότητες **12** και **13** τα datasets `MNIST` και `FashionMNIST` κατεβαίνουν αυτόματα στον φάκελο `data/` κατά την πρώτη εκτέλεση.
