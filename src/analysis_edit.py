"""How much did the LLM change? Error rate of HWT vs HLT against the edit distance inside each group.

Each dev group holds one HWT and one HLT text from the same source. We measure how far the
refined text moved from the human one (1 - difflib similarity over word tokens; characters for
zh) and ask whether the detector's HWT/HLT errors concentrate where the LLM changed little.

    python src/analysis_edit.py --probs final/s42/dev_probs.npy final/s13/dev_probs.npy

Predictions are the raw argmax of the averaged probabilities (no recalibration, which was fit on
these same rows). This is an in-language analysis: every dev language was seen in training.
"""
import argparse
import difflib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from data import read_jsonl


def tokens(text, lang):
    return list(text) if lang == "zh" else text.split()


def edit_dist(a, b):
    """1 - Ratcliff/Obershelp similarity; 0 = identical, 1 = nothing shared."""
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return 1.0 - sm.ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", nargs="+", required=True)
    ap.add_argument("--dev", default="data/splits/dev.jsonl")
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=600, help="truncate long texts for speed")
    ap.add_argument("--out", default="results/edit_distance.json")
    ap.add_argument("--fig", default="results/fig_edit_distance.png")
    args = ap.parse_args()

    rows = read_jsonl(args.dev)
    P = np.mean([np.load(p) for p in args.probs], axis=0)
    assert len(P) == len(rows)
    pred = P.argmax(1)

    groups = defaultdict(dict)
    for i, r in enumerate(rows):
        groups[r["group_id"]][r["label"]] = i
    recs = []
    for g, d in groups.items():
        if 0 not in d or 2 not in d:
            continue
        h, f = d[0], d[2]
        lang = rows[h]["lang"]
        a = tokens(rows[h]["text"], lang)[: args.max_tokens]
        b = tokens(rows[f]["text"], lang)[: args.max_tokens]
        recs.append({"group": g, "lang": lang, "dist": edit_dist(a, b),
                     "hwt_pred": int(pred[h]), "hlt_pred": int(pred[f]),
                     "p_hlt_on_hwt": float(P[h, 2]), "p_hwt_on_hlt": float(P[f, 0])})
    print(f"groups with HWT and HLT: {len(recs)}")

    d = np.array([r["dist"] for r in recs])
    edges = np.quantile(d, np.linspace(0, 1, args.bins + 1))
    b_idx = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, args.bins - 1)
    table = []
    print(f"{'bin':>3} {'edit dist':>15} {'n':>5} {'HWT->HLT':>9} {'HLT->HWT':>9} {'pair err':>9}")
    for k in range(args.bins):
        sel = [r for r, bi in zip(recs, b_idx) if bi == k]
        n = len(sel)
        hwt_err = np.mean([r["hwt_pred"] == 2 for r in sel])
        hlt_err = np.mean([r["hlt_pred"] == 0 for r in sel])
        both = np.mean([(r["hwt_pred"] == 2) or (r["hlt_pred"] == 0) for r in sel])
        lo, hi = edges[k], edges[k + 1]
        table.append({"bin": k, "lo": float(lo), "hi": float(hi), "n": n,
                      "hwt_as_hlt": float(hwt_err), "hlt_as_hwt": float(hlt_err),
                      "any_pair_error": float(both),
                      "mean_p_hlt_on_hwt": float(np.mean([r["p_hlt_on_hwt"] for r in sel])),
                      "mean_p_hwt_on_hlt": float(np.mean([r["p_hwt_on_hlt"] for r in sel]))})
        print(f"{k:>3} {lo:6.3f}-{hi:6.3f} {n:>7} {hwt_err:9.3f} {hlt_err:9.3f} {both:9.3f}")

    per_lang = {}
    print("\nper language: median edit dist, HLT->HWT rate in lowest vs highest half")
    for lang in sorted({r["lang"] for r in recs}):
        sel = [r for r in recs if r["lang"] == lang]
        ds = np.array([r["dist"] for r in sel])
        med = float(np.median(ds))
        low = [r for r in sel if r["dist"] <= med]
        high = [r for r in sel if r["dist"] > med]
        rate = lambda s, key, v: float(np.mean([r[key] == v for r in s])) if s else float("nan")
        per_lang[lang] = {"n": len(sel), "median_dist": med,
                          "hlt_as_hwt_low": rate(low, "hlt_pred", 0), "hlt_as_hwt_high": rate(high, "hlt_pred", 0),
                          "hwt_as_hlt_low": rate(low, "hwt_pred", 2), "hwt_as_hlt_high": rate(high, "hwt_pred", 2)}
        v = per_lang[lang]
        print(f"  {lang} n={v['n']:4d} median={med:.3f}  HLT->HWT low/high {v['hlt_as_hwt_low']:.3f}/{v['hlt_as_hwt_high']:.3f}"
              f"  HWT->HLT low/high {v['hwt_as_hlt_low']:.3f}/{v['hwt_as_hlt_high']:.3f}")

    rho = float(np.corrcoef(np.argsort(np.argsort(d)),
                            np.argsort(np.argsort([r["p_hwt_on_hlt"] for r in recs])))[0, 1])
    print(f"\nSpearman(edit dist, P(HWT) on the HLT text) = {rho:.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"probs": args.probs, "bins": table, "per_lang": per_lang, "spearman_dist_p_hwt_on_hlt": rho},
              open(args.out, "w"), indent=2)
    print(f"wrote {args.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = [(t["lo"] + t["hi"]) / 2 for t in table]
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        ax.plot(x, [t["hlt_as_hwt"] for t in table], "o-", label="HLT predicted HWT")
        ax.plot(x, [t["hwt_as_hlt"] for t in table], "s--", label="HWT predicted HLT")
        ax.set_xlabel("edit distance HWT to HLT (bin midpoint)")
        ax.set_ylabel("error rate")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(args.fig, dpi=200)
        print(f"wrote {args.fig}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
