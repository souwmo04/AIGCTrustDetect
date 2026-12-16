"""Fit the final recalibration: logistic regression on XLM-R dev log-probs, saved for test time.

This is the "xlmr-recal" row of fuse.py, refit on the dev rows of all six training languages.
With several runs (seeds), their dev probabilities are averaged first, the same way predict.py
averages test probabilities.

    python src/recal.py --runs runs/final-s42 runs/final-s13 --out runs/recal.joblib

It also prints a leave-one-language-out check on dev: for each language, fit on the other five
and score that one. The final models were trained on all six languages, so this is a sanity check
of the recalibrator, not a zero-shot estimate (that is the LOLO table in the README).
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import read_jsonl
from fuse import SEEN, hwt_as_hlt, lr
from metrics import macro_f1


def log_probs(P):
    return np.log(np.clip(P, 1e-6, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs holding dev_probs.npy")
    ap.add_argument("--dev", default="data/splits/dev.jsonl")
    ap.add_argument("--out", default="runs/recal.joblib")
    args = ap.parse_args()

    rows = read_jsonl(args.dev)
    y = np.array([r["label"] for r in rows])
    lang = np.array([r["lang"] for r in rows])
    P = np.mean([np.load(Path(r) / "dev_probs.npy") for r in args.runs], axis=0)
    assert len(P) == len(rows), "dev_probs.npy must follow dev.jsonl order"
    X = log_probs(P)

    print(f"dev rows {len(rows)}, runs averaged: {len(args.runs)}")
    print(f"   raw argmax F1 {macro_f1(y, P.argmax(1)):.4f}   HWT->HLT {hwt_as_hlt(y, P.argmax(1))}")
    for L in SEEN:
        tr, te = lang != L, lang == L
        if not te.any():
            continue
        p = lr().fit(X[tr], y[tr]).predict(X[te])
        print(f"   {L}: raw {macro_f1(y[te], P[te].argmax(1)):.4f} -> recal (fit on other 5) "
              f"{macro_f1(y[te], p):.4f}   HWT->HLT {hwt_as_hlt(y[te], P[te].argmax(1))} -> "
              f"{hwt_as_hlt(y[te], p)}")

    model = lr().fit(X, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "runs": [str(r) for r in args.runs]}, args.out)
    print(f"saved recalibrator ({len(args.runs)} runs) to {args.out}")


if __name__ == "__main__":
    main()
