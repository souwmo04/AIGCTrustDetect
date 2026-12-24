"""Boundary-specialist cascade.

The base classifier decides how much mass goes to LGT. The human/refined split of the remaining
mass (HWT + HLT) is taken partly from the specialist, which was trained only on HWT-vs-HLT pairs:

    split = (1 - a) * base split + a * specialist split

a = 0 is the base system; a = 1 lets the specialist decide the split alone.

Dev:  python src/cascade.py --base runs/qwen35-4b/dev_probs.npy ... --spec runs/spec-pair/dev_probs.npy
Test: python src/cascade.py --base ... --spec ... --alpha 0.5 --rows data/testp2.json --out-zip submissions/p2.zip
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import load_json, read_jsonl
from metrics import macro_f1


def combine(P, S, a):
    m = P[:, 0] + P[:, 2]
    base = P[:, [0, 2]] / np.maximum(m, 1e-9)[:, None]
    q = S[:, [0, 2]] / np.maximum(S[:, 0] + S[:, 2], 1e-9)[:, None]
    split = (1 - a) * base + a * q
    return np.stack([m * split[:, 0], P[:, 1], m * split[:, 1]], 1)


def token_lengths(rows, cache):
    if Path(cache).exists():
        return np.load(cache)
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(
        "D:/langcode model/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    n = np.array([len(x) for x in tk([r["text"] for r in rows], add_special_tokens=False)["input_ids"]])
    np.save(cache, n)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True, help="probs .npy files, averaged")
    ap.add_argument("--spec", nargs="+", required=True, help="specialist probs .npy files, averaged")
    ap.add_argument("--rows", default="data/splits/dev.jsonl")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--long", type=int, default=1024, help="long-text threshold in tokens")
    ap.add_argument("--out-zip", default="", help="write prediction.json for the first alpha into this zip")
    args = ap.parse_args()

    P = np.mean([np.load(f) for f in args.base], 0)
    S = np.mean([np.load(f) for f in args.spec], 0)
    rows = read_jsonl(args.rows) if args.rows.endswith(".jsonl") else load_json(args.rows)
    assert len(rows) == len(P) == len(S)

    if args.out_zip:
        pred = combine(P, S, args.alpha[0]).argmax(1)
        Path(args.out_zip).parent.mkdir(parents=True, exist_ok=True)
        np.save(Path(args.out_zip).with_suffix(".probs.npy"), combine(P, S, args.alpha[0]))
        with zipfile.ZipFile(args.out_zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("prediction.json", json.dumps([{"id": r["id"], "label": int(p)} for r, p in zip(rows, pred)]))
        print(f"wrote {args.out_zip}: {len(pred)} rows, counts {np.bincount(pred, minlength=3).tolist()}")
        return

    y = np.array([r["label"] for r in rows])
    n = token_lengths(rows, Path(args.rows).with_suffix(".ntok.npy"))
    lg = n > args.long
    print(f"{len(y)} rows, {lg.sum()} longer than {args.long} tokens")
    print("alpha   all      long     short")
    for a in args.alpha:
        pr = combine(P, S, a).argmax(1)
        print(f"{a:<6}  {macro_f1(y, pr):.4f}   {macro_f1(y[lg], pr[lg]):.4f}   {macro_f1(y[~lg], pr[~lg]):.4f}")


if __name__ == "__main__":
    main()
