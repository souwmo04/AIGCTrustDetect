"""Leave-one-language-out evaluation of likelihood features, alone and fused with XLM-R.

Everything here is fitted on dev rows of the seen languages and scored on the dev rows of the
held-out language, so the held-out language is never used for fitting. The XLM-R probabilities
come from a model trained without that language (runs/lolo-base-<L>/dev_probs.npy).

    python src/fuse.py --feats feats/dev_qwen15.npy \
        --probs zh=runs/lolo-base-zh/dev_probs.npy ar=runs/lolo-base-ar/dev_probs.npy

Rows compared for each held-out language L:
  xlmr            argmax of the LOLO XLM-R probabilities (the baseline)
  xlmr-recal      logistic regression on log-probs only (controls for plain recalibration)
  lik             logistic regression on likelihood features only
  lik-gbm         gradient boosting on likelihood features only
  fused           logistic regression on log-probs + likelihood features
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from data import read_jsonl
from metrics import macro_f1

SEEN = ["ar", "de", "en", "fr", "pt", "zh"]


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def hwt_as_hlt(y, p):
    return int(((y == 0) & (p == 2)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--probs", nargs="*", default=[], help="LANG=path to LOLO dev_probs.npy")
    ap.add_argument("--langs", default="", help="held-out languages for features only (default: all)")
    ap.add_argument("--dev", default="data/splits/dev.jsonl")
    ap.add_argument("--out", default="results/fuse.json")
    args = ap.parse_args()

    rows = read_jsonl(args.dev)
    feats = np.load(args.feats)
    ids = json.load(open(Path(args.feats).with_suffix(".ids.json")))
    assert ids == [r["id"] for r in rows], "feature rows must follow dev.jsonl order"
    y = np.array([r["label"] for r in rows])
    lang = np.array([r["lang"] for r in rows])
    probs = {k: np.load(v) for k, v in (p.split("=", 1) for p in args.probs)}
    langs = [l for l in args.langs.split(",") if l] or SEEN

    results = {}
    for L in langs:
        tr = np.isin(lang, [s for s in SEEN if s != L])
        te = lang == L
        res = {}

        def fit(name, model, X):
            model.fit(X[tr], y[tr])
            p = model.predict(X[te])
            res[name] = {"f1": round(macro_f1(y[te], p), 4), "hwt_as_hlt": hwt_as_hlt(y[te], p)}

        fit("lik", lr(), feats)
        fit("lik-gbm", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05), feats)
        if L in probs:
            P = probs[L]
            assert len(P) == len(rows)
            p = P[te].argmax(1)
            res["xlmr"] = {"f1": round(macro_f1(y[te], p), 4), "hwt_as_hlt": hwt_as_hlt(y[te], p)}
            lp = np.log(np.clip(P, 1e-6, 1))
            fit("xlmr-recal", lr(), lp)
            fit("fused", lr(), np.hstack([lp, feats]))
        results[L] = res
        print(f"== held out {L} (n={te.sum()}, HWT={int((y[te] == 0).sum())})")
        for k, v in res.items():
            print(f"   {k:11s} F1 {v['f1']:.4f}   HWT->HLT {v['hwt_as_hlt']}")

    # mean over the held-out languages that have every row (those with LOLO XLM-R probs)
    full = [L for L in langs if L in probs] or langs
    print(f"== mean over {','.join(full)}")
    for k in results[full[0]]:
        print(f"   {k:11s} F1 {np.mean([results[L][k]['f1'] for L in full]):.4f}")

    # per-feature analysis: each feature alone, and fused minus one feature (mean held-out F1)
    from likelihood import FEATS
    feat_rows = {}
    for j, name in enumerate(FEATS):
        alone, drop = [], []
        for L in full:
            tr = np.isin(lang, [s for s in SEEN if s != L])
            te = lang == L
            m = lr().fit(feats[tr][:, [j]], y[tr])
            alone.append(macro_f1(y[te], m.predict(feats[te][:, [j]])))
            if L in probs:
                X = np.hstack([np.log(np.clip(probs[L], 1e-6, 1)), np.delete(feats, j, axis=1)])
                drop.append(macro_f1(y[te], lr().fit(X[tr], y[tr]).predict(X[te])))
        feat_rows[name] = {"alone": round(float(np.mean(alone)), 4),
                           "fused_without": round(float(np.mean(drop)), 4) if drop else None}
    print("== per feature (mean held-out F1): alone | fused without it")
    for name, v in feat_rows.items():
        print(f"   {name:9s} {v['alone']:.4f} | {v['fused_without']}")
    results["_per_feature"] = feat_rows

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
