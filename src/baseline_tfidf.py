"""Fast CPU baseline: character n-gram TF-IDF + logistic regression.

    python src/baseline_tfidf.py --splits data/splits
"""
import argparse
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import read_jsonl
from metrics import report


def fit_tfidf(train, max_features=300_000, max_chars=3000):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True,
                          max_features=max_features, min_df=3)
    X = vec.fit_transform([r["text"][:max_chars] for r in train])
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X, [r["label"] for r in train])
    return vec, clf


def predict_tfidf(model, rows, max_chars=3000):
    vec, clf = model
    return clf.predict_proba(vec.transform([r["text"][:max_chars] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--max-features", type=int, default=300_000)
    ap.add_argument("--max-chars", type=int, default=3000)
    args = ap.parse_args()

    train = read_jsonl(f"{args.splits}/train.jsonl")
    dev = read_jsonl(f"{args.splits}/dev.jsonl")
    t0 = time.time()
    model = fit_tfidf(train, args.max_features, args.max_chars)
    pred = predict_tfidf(model, dev, args.max_chars).argmax(-1)
    text, _ = report([r["label"] for r in dev], pred, [r["lang"] for r in dev])
    print(text)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
