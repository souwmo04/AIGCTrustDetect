"""Leave-one-language-out (LOLO) evaluation.

For each training language L: train on the other languages, test on L's dev texts.
This simulates the official test, where Spanish and Russian have no training data.

    python src/lolo.py --method tfidf --out results/lolo_tfidf.json

For the encoder models, run train.py once per language with --exclude-langs L
(see scripts/run_lolo_encoder.sh); each run reports per-language dev scores.
"""
import argparse
import json
import time
from pathlib import Path

from baseline_tfidf import fit_tfidf, predict_tfidf
from data import read_jsonl
from metrics import macro_f1

LANGS = ["ar", "de", "en", "fr", "pt", "zh"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="tfidf", choices=["tfidf"])
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--out", default="results/lolo_tfidf.json")
    args = ap.parse_args()

    train = read_jsonl(f"{args.splits}/train.jsonl")
    dev = read_jsonl(f"{args.splits}/dev.jsonl")
    results = {}
    for held in args.langs.split(","):
        t0 = time.time()
        model = fit_tfidf([r for r in train if r["lang"] != held])
        test = [r for r in dev if r["lang"] == held]
        pred = predict_tfidf(model, test).argmax(-1)
        f1 = macro_f1([r["label"] for r in test], pred)
        results[held] = {"macro_f1": round(f1, 4), "n": len(test)}
        print(f"held-out {held}: Macro-F1 {f1:.4f} (n={len(test)}, {time.time() - t0:.0f}s)", flush=True)
    results["mean"] = round(sum(v["macro_f1"] for v in results.values()) / len(results), 4)
    print(f"mean LOLO Macro-F1: {results['mean']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
