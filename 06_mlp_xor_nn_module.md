# 06 - MLP με nn.Module και torch.optim.SGD για το XOR

## Περιγραφή
Αναδιοργάνωση του MLP για την πύλη **XOR** με το τυπικό ιδιωματικό μοτίβο του `PyTorch`: κλάση μοντέλου που κληρονομεί από `nn.Module`, έτοιμα στρώματα `nn.Linear`, συνάρτηση απώλειας `nn.MSELoss` και βελτιστοποιητή `torch.optim.SGD`.

## Βασικές Έννοιες
- **Μοντέλο (`simpleMLP`):**
  - `self.hidden = nn.Linear(2, 4)`
  - `self.output = nn.Linear(4, 1)`
  - `self.sigmoid = nn.Sigmoid()`
- **Loss:** `nn.MSELoss()`
- **Optimizer:** `torch.optim.SGD(model.parameters(), lr=2.0)`
- **Εκπαίδευση:** `epochs = 2000`, `optimizer.zero_grad() -> loss.backward() -> optimizer.step()`
- **Αξιολόγηση:** `model.eval()` και `with torch.no_grad():` με υπολογισμό `Accuracy`

## Εξαρτήσεις
- `torch`

## Εκτέλεση
```bash
python 06_mlp_xor_nn_module.py
```

## Αναμενόμενη Έξοδος
- Εξέλιξη του `Loss` ανά 500 εποχές
- Τελικές πιθανότητες, προβλέψεις για τα 4 ζεύγη εισόδου και τελικό `Accuracy`
