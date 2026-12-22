"""Error analysis on dev from saved probabilities (no GPU).

Confusion matrix, per-language F1, calibration (ECE), and accuracy/confidence by
token length. Writes results/error_analysis.json, results/error_examples.jsonl and
results/fig_conf_by_length.png.

    python src/analysis_errors.py --probs preds/devA_w3.probs.npy preds/devB_w3.probs.npy
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix

from data import read_jsonl
from metrics import LABEL_NAMES, macro_f1

LEN_BINS = [0, 256, 512, 1024, 2048, 10**9]


def ece(conf, correct, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/splits/dev.jsonl")
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--tokenizer", default="D:/langcode model/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-examples", type=int, default=40)
    args = ap.parse_args()

    dev = read_jsonl(args.dev)
    P = np.mean([np.load(p) for p in args.probs], axis=0)
    y = np.array([r["label"] for r in dev])
    pred = P.argmax(1)
    conf = P.max(1)
    correct = (pred == y).astype(float)
    langs = np.array([r["lang"] for r in dev])

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ntok = np.array([len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in dev])

    res = {
        "probs": args.probs,
        "macro_f1": round(macro_f1(y, pred), 4),
        "accuracy": round(correct.mean(), 4),
        "confusion": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "per_lang": {l: round(macro_f1(y[langs == l], pred[langs == l]), 4) for l in sorted(set(langs))},
        "ece": round(ece(conf, correct), 4),
        "by_length": [],
    }
    for lo, hi in zip(LEN_BINS[:-1], LEN_BINS[1:]):
        m = (ntok >= lo) & (ntok < hi)
        if m.sum() == 0:
            continue
        res["by_length"].append({
            "bin": f"{lo}-{hi if hi < 10**9 else 'inf'}", "n": int(m.sum()),
            "macro_f1": round(macro_f1(y[m], pred[m]), 4),
            "accuracy": round(correct[m].mean(), 4),
            "mean_conf": round(conf[m].mean(), 4),
            "low_conf_rate": round((conf[m] < 0.9).mean(), 4),
        })
    # Which errors dominate: count off-diagonal pairs.
    res["error_pairs"] = {f"{LABEL_NAMES[g]}->{LABEL_NAMES[p]}": int(((y == g) & (pred == p)).sum())
                          for g in range(3) for p in range(3) if g != p}

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "error_analysis.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")

    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])][: args.n_examples]   # most confident errors first
    with open(out / "error_examples.jsonl", "w", encoding="utf-8") as f:
        for i in wrong:
            r = dev[i]
            f.write(json.dumps({"id": r["id"], "lang": r["lang"], "gold": LABEL_NAMES[y[i]],
                                "pred": LABEL_NAMES[pred[i]], "conf": round(float(conf[i]), 4),
                                "tokens": int(ntok[i]), "text": r["text"][:600]}, ensure_ascii=False) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bl = res["by_length"]
    xs = range(len(bl))
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(xs, [b["macro_f1"] for b in bl], marker="o", label="Macro-F1")
    ax.plot(xs, [1 - b["low_conf_rate"] for b in bl], marker="s", label="share conf ≥ 0.9")
    ax.set_xticks(list(xs), [b["bin"] for b in bl], rotation=20)
    ax.set_xlabel("text length (tokens)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_conf_by_length.png", dpi=200)
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
