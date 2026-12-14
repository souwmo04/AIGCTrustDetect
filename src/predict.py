"""Write prediction.json for an official test file (id, lang, text -> id, label).

Each text is classified independently, as the competition rules require.
    python src/predict.py --model runs/xlmr-base/best --test data/testp1.json --out submissions/p1/prediction.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from data import load_json
from model import ProcessDetector
from train import predict_proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="prediction.json")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--ord-mix", type=float, default=0.5)
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")
    ap.add_argument("--save-probs", default="", help="optional .npy path, for ensembling")
    args = ap.parse_args()

    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(f"{args.model}/encoder")
    model = ProcessDetector.load(args.model).to(device)
    rows = load_json(args.test)
    probs = predict_proba(model, rows, tok, args.max_len, args.batch_size, device, args.ord_mix)
    if args.save_probs:
        import numpy as np
        np.save(args.save_probs, probs)
    preds = [{"id": r["id"], "label": int(p)} for r, p in zip(rows, probs.argmax(-1))]

    assert len(preds) == len({p["id"] for p in preds}) == len(rows), "ids must be unique and complete"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False)
    print(f"wrote {len(preds)} predictions to {args.out}; label counts {dict(Counter(p['label'] for p in preds))}")


if __name__ == "__main__":
    main()
