"""Summarise LLM leave-one-language-out runs (runs/lolo-*) into results/lolo_llm.json.

For each language L: Macro-F1 on L's dev texts when L was held out of training,
next to the all-language control trained with the same number of groups.
"""
import json
from pathlib import Path

LANGS = ["ar", "de", "en", "fr", "pt", "zh"]


def per_lang(run):
    p = Path(f"runs/{run}/dev_scores.json")
    if not p.exists():
        return None
    import numpy as np
    from data import read_jsonl
    from metrics import macro_f1
    dev = read_jsonl("data/splits/dev.jsonl")
    P = np.load(f"runs/{run}/dev_probs.npy")
    out = {}
    for l in LANGS:
        idx = [i for i, r in enumerate(dev) if r["lang"] == l]
        out[l] = macro_f1([dev[i]["label"] for i in idx], P[idx].argmax(1))
    return out


def main():
    ctrl = per_lang("lolo-all")
    res = {}
    for l in LANGS:
        held = per_lang(f"lolo-{l}")
        res[l] = {"held_out": round(held[l], 4) if held else None,
                  "control": round(ctrl[l], 4) if ctrl else None}
        if held and ctrl:
            res[l]["drop"] = round(ctrl[l] - held[l], 4)
    Path("results").mkdir(exist_ok=True)
    Path("results/lolo_llm.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    main()
