"""Official metric (Macro-F1 over 3 classes) plus per-language and confusion reports."""
from collections import defaultdict

from sklearn.metrics import confusion_matrix, f1_score

LABEL_NAMES = ["HWT", "LGT", "HLT"]


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)


def report(y_true, y_pred, langs=None):
    """Return a printable report string and a dict of scores."""
    scores = {"macro_f1": macro_f1(y_true, y_pred)}
    per_class = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    lines = [f"Macro-F1: {scores['macro_f1']:.4f}",
             "Per-class F1: " + "  ".join(f"{n}={v:.4f}" for n, v in zip(LABEL_NAMES, per_class))]
    if langs is not None:
        by = defaultdict(lambda: ([], []))
        for t, p, l in zip(y_true, y_pred, langs):
            by[l][0].append(t)
            by[l][1].append(p)
        lines.append("Per-language Macro-F1:")
        for l in sorted(by):
            s = macro_f1(*by[l])
            scores[f"f1_{l}"] = s
            lines.append(f"  {l:>4}  n={len(by[l][0]):>5}  {s:.4f}")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    lines.append("Confusion (rows=gold, cols=pred)  " + " ".join(f"{n:>6}" for n in LABEL_NAMES))
    for n, row in zip(LABEL_NAMES, cm):
        lines.append(f"  {n:>30}  " + " ".join(f"{v:>6}" for v in row))
    return "\n".join(lines), scores
