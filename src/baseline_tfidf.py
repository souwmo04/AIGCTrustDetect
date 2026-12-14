"""Fast CPU baseline: character n-gram TF-IDF + logistic regression.

Gives a quick reference number for the paper's results table.
    python src/baseline_tfidf.py --splits data/splits
"""
import argparse
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import read_jsonl
from metrics import report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--max-features", type=int, default=300_000)
    ap.add_argument("--max-chars", type=int, default=3000)
    args = ap.parse_args()

    train = read_jsonl(f"{args.splits}/train.jsonl")
    dev = read_jsonl(f"{args.splits}/dev.jsonl")
    clip = lambda rows: [r["text"][: args.max_chars] for r in rows]

    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True,
                          max_features=args.max_features, min_df=3)
    Xtr = vec.fit_transform(clip(train))
    Xdv = vec.transform(clip(dev))
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(Xtr, [r["label"] for r in train])
    pred = clf.predict(Xdv)
    text, _ = report([r["label"] for r in dev], pred, [r["lang"] for r in dev])
    print(text)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
