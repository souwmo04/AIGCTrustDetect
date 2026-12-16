"""Write prediction.json for an official test file (id, lang, text -> id, label).

Each text is classified independently, as the competition rules require.
    python src/predict.py --model runs/final-s42/best runs/final-s13/best --recal runs/recal.joblib \
        --test data/testp1.json --out submissions/p1/prediction.json

With several --model paths, their probabilities are averaged (seed ensemble). With --recal, the
averaged log-probs go through the logistic regression fit by recal.py on dev. The test file may be
.json (official format) or .jsonl (e.g. data/splits/dev.jsonl for a dry run); if rows carry a
label, Macro-F1 is printed.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from data import load_json, read_jsonl
from model import ProcessDetector
from train import predict_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="one or more run/best dirs")
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="prediction.json")
    ap.add_argument("--recal", default="", help="recalibrator from recal.py (optional)")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ord-mix", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (debug)")
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")
    ap.add_argument("--save-probs", default="", help="optional .npy path for the averaged probs")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_jsonl(args.test) if args.test.endswith(".jsonl") else load_json(args.test)
    if args.limit:
        rows = rows[: args.limit]
    for k in ("id", "text"):
        assert all(k in r for r in rows), f"every test row needs '{k}'"

    all_probs = []
    for m in args.model:
        tok = AutoTokenizer.from_pretrained(f"{m}/encoder")
        model = ProcessDetector.load(m).to(device)
        all_probs.append(predict_proba(model, rows, tok, args.max_len, args.batch_size, device,
                                       args.ord_mix))
        print(f"scored {len(rows)} rows with {m}", flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    probs = np.mean(all_probs, axis=0)
    if args.save_probs:
        Path(args.save_probs).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_probs, probs)

    labels = probs.argmax(-1)
    if args.recal:
        import joblib
        rec = joblib.load(args.recal)
        if len(rec["runs"]) != len(args.model):
            print(f"warning: recalibrator was fit on {len(rec['runs'])} runs, predicting with "
                  f"{len(args.model)}")
        labels = rec["model"].predict(np.log(np.clip(probs, 1e-6, 1)))

    preds = [{"id": r["id"], "label": int(p)} for r, p in zip(rows, labels)]
    assert len(preds) == len({p["id"] for p in preds}) == len(rows), "ids must be unique and complete"
    assert all(p["label"] in (0, 1, 2) for p in preds)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False)
    print(f"wrote {len(preds)} predictions to {args.out}; label counts "
          f"{dict(sorted(Counter(p['label'] for p in preds).items()))}")
    if "lang" in rows[0]:
        print("rows per language:", dict(Counter(r["lang"] for r in rows)))

    if all("label" in r for r in rows):
        from metrics import macro_f1
        y = np.array([r["label"] for r in rows])
        print(f"Macro-F1 raw {macro_f1(y, probs.argmax(-1)):.4f}"
              + (f", recalibrated {macro_f1(y, labels):.4f}" if args.recal else ""))


if __name__ == "__main__":
    main()
