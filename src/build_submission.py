"""Average the six Phase 2 prediction runs and build the submission ZIP.

    final = ( mean(A_w1, B_w1, A_w3, B_w3) + mean(9b_w1, 9b_w3) ) / 2, then argmax

A, B: Qwen3.5-4B models; 9b: Qwen3.5-9B-Base; w1/w3: up to 1 or 3 windows of 512 tokens per text.
Weights are fixed and equal; each text is scored on its own.

    python src/build_submission.py --test data/testp2.json --prefix preds/p2_ --out submissions/p2-9b4b.zip
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

REPO = "https://github.com/souwmo04/AIGCTrustDetect"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/testp2.json")
    ap.add_argument("--prefix", default="preds/p2_")
    ap.add_argument("--report", default="report/technical_report.pdf")
    ap.add_argument("--out", default="submissions/p2-9b4b.zip")
    a = ap.parse_args()

    ids = [r["id"] for r in json.load(open(a.test, encoding="utf-8"))]

    def load(name):
        # the .json written next to the probabilities proves the row order
        assert [r["id"] for r in json.load(open(f"{a.prefix}{name}.json"))] == ids, f"{name}: id order differs"
        P = np.load(f"{a.prefix}{name}.probs.npy")
        assert P.shape == (len(ids), 3) and np.isfinite(P).all(), name
        return P

    m4 = np.mean([load(n) for n in ("A_w1", "B_w1", "A_w3", "B_w3")], 0)
    m9 = np.mean([load(n) for n in ("9b_w1", "9b_w3")], 0)
    pred = ((m4 + m9) / 2).argmax(1)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("prediction.json", json.dumps([{"id": i, "label": int(p)} for i, p in zip(ids, pred)]))
        z.write(a.report, "technical_report.pdf")
        z.writestr("github_url.txt", REPO + "\n")

    with zipfile.ZipFile(a.out) as z:  # re-read and validate what was written
        assert sorted(z.namelist()) == ["github_url.txt", "prediction.json", "technical_report.pdf"]
        back = json.loads(z.read("prediction.json"))
        assert [r["id"] for r in back] == ids and all(type(r["label"]) is int and r["label"] in (0, 1, 2) for r in back)
        assert z.read("technical_report.pdf")[:5] == b"%PDF-"
    print(f"wrote {a.out}: {len(ids)} predictions, format checks passed")


if __name__ == "__main__":
    main()
