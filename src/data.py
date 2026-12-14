"""Data utilities: load official files, guess language, make a group-level split.

Usage:
    python src/data.py --train data/train.json --out data/splits --dev-frac 0.1
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

LABELS = {"human_written_text": 0, "llm_generated_text": 1, "llm_refined_text": 2}
LABEL_NAMES = ["HWT", "LGT", "HLT"]

# --- lightweight language guess (training file has no `lang` field) ---------
_STOP = {
    "en": "the and of to in is that for with as was on are by this it from be".split(),
    "fr": "le la les des et est une dans pour que qui sur pas du au avec sont".split(),
    "de": "der die und das ist nicht ein eine zu mit den von sich auf für dem".split(),
    "es": "el la los las y es una que en por para con del se como pero más".split(),
    "pt": "o a os as e é uma que em por para com do da não se mais como".split(),
}
_WORD = re.compile(r"[a-zA-Zà-ÿßçãõñ]+")


def guess_lang(text: str) -> str:
    sample = text[:2000]
    n = max(len(sample), 1)
    arabic = sum("؀" <= c <= "ۿ" for c in sample)
    cjk = sum("一" <= c <= "鿿" for c in sample)
    cyr = sum("Ѐ" <= c <= "ӿ" for c in sample)
    if arabic / n > 0.2:
        return "ar"
    if cjk / n > 0.15:
        return "zh"
    if cyr / n > 0.2:
        return "ru"
    words = [w.lower() for w in _WORD.findall(sample)]
    counts = Counter(words)
    scores = {lang: sum(counts[w] for w in sw) for lang, sw in _STOP.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "unk"
    if best in ("pt", "es"):  # shared stopwords: decide on distinctive spellings
        low = sample.lower()
        pt = len(_PT_MARK.findall(low))
        es = len(_ES_MARK.findall(low))
        if pt != es:
            best = "pt" if pt > es else "es"
    return best


_PT_MARK = re.compile(r"ção|ções|[ãõ]|\bnão\b|\bcom\b|\bdo\b|\bda\b")
_ES_MARK = re.compile(r"ción|ciones|ñ|\bdel\b|\blos\b|\bcon\b|\bel\b")


# --- loading -----------------------------------------------------------------
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def flatten_train(groups):
    """Turn grouped training records into one row per text."""
    rows = []
    for g in groups:
        lang = guess_lang(g["human_written_text"])
        for field, label in LABELS.items():
            rows.append({"id": f'{g["group_id"]}-{label}', "group_id": g["group_id"],
                         "lang": lang, "text": g[field], "label": label})
    return rows


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def group_split(rows, dev_frac, seed):
    """Split by group_id, stratified by language, so a group's 3 texts stay together."""
    by_lang = defaultdict(set)
    for r in rows:
        by_lang[r["lang"]].add(r["group_id"])
    rng = random.Random(seed)
    dev_groups = set()
    for lang, gids in sorted(by_lang.items()):
        gids = sorted(gids)
        rng.shuffle(gids)
        dev_groups.update(gids[: max(1, int(len(gids) * dev_frac))])
    train = [r for r in rows if r["group_id"] not in dev_groups]
    dev = [r for r in rows if r["group_id"] in dev_groups]
    return train, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.json")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = flatten_train(load_json(args.train))
    train, dev = group_split(rows, args.dev_frac, args.seed)
    write_jsonl(train, f"{args.out}/train.jsonl")
    write_jsonl(dev, f"{args.out}/dev.jsonl")
    langs = Counter(r["lang"] for r in rows if r["label"] == 0)
    print(f"groups per guessed language: {dict(sorted(langs.items()))}")
    print(f"train texts: {len(train)}  dev texts: {len(dev)}")


if __name__ == "__main__":
    main()
