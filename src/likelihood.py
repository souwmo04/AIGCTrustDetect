"""Likelihood features from an observer / performer pair of causal LMs.

The two models share a tokenizer: a base LM (observer) and its instruction-tuned twin
(performer). Per text we compute, over the first --max-len tokens:

  obs_lp      mean log-prob of the text under the observer          (fluency to a base LM)
  perf_lp     mean log-prob under the performer                     (fluency to a chat LM)
  delta_lp    perf_lp - obs_lp                                      (does a chat model "prefer" it?)
  obs_ent     mean observer entropy                                 (how open the next token was)
  xent        mean cross-entropy, performer probs vs observer logs (Binoculars denominator)
  bino        -obs_lp / xent                                        (Binoculars score)
  lp_std      std of observer token log-probs                       (burstiness)
  top1        share of tokens that are the observer's top-1 choice
  log_rank    mean log(1 + rank) of the true token under the observer
  n_tok       number of scored tokens (log)

Ratios such as bino and delta_lp are normalised within one text, so they need no
per-language statistics; that is the point for unseen languages. Each text is scored on
its own; no test statistics are used.

    python src/likelihood.py --split dev --out feats/dev_qwen15.npy
    python src/likelihood.py --split train --shard 0/2 --out feats/train_qwen15.0.npy
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from data import read_jsonl

FEATS = ["obs_lp", "perf_lp", "delta_lp", "obs_ent", "xent", "bino",
         "lp_std", "top1", "log_rank", "n_tok"]


@torch.no_grad()
def score_batch(obs, perf, enc):
    ids, mask = enc["input_ids"], enc["attention_mask"]
    lo = obs(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    lp = perf(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
    tgt, m = ids[:, 1:], mask[:, 1:].float()
    n = m.sum(1).clamp(min=1)

    lso = F.log_softmax(lo, -1)
    lsp = F.log_softmax(lp, -1)
    tok_o = lso.gather(-1, tgt[..., None])[..., 0]
    tok_p = lsp.gather(-1, tgt[..., None])[..., 0]
    po = lso.exp()
    ent = -(po * lso).sum(-1)
    xent = -(lsp.exp() * lso).sum(-1)
    rank = (lo > lo.gather(-1, tgt[..., None])).sum(-1).float()
    top1 = (rank == 0).float()

    def mean(x):
        return (x * m).sum(1) / n

    obs_lp, perf_lp, xe = mean(tok_o), mean(tok_p), mean(xent)
    var = mean((tok_o - obs_lp[:, None]) ** 2)
    out = torch.stack([
        obs_lp, perf_lp, perf_lp - obs_lp, mean(ent), xe, -obs_lp / xe.clamp(min=1e-6),
        var.sqrt(), mean(top1), mean(torch.log1p(rank)), torch.log(n),
    ], 1)
    return out.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--performer", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--split", default="dev", help="dev, train, or a path to a .jsonl/.json")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=2)  # vocab-size logits are large
    ap.add_argument("--shard", default="0/1", help="i/n: score every n-th row starting at i")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    path = args.split if args.split.endswith((".jsonl", ".json")) else f"{args.splits}/{args.split}.jsonl"
    rows = read_jsonl(path) if path.endswith(".jsonl") else json.load(open(path, encoding="utf-8"))
    i, n = map(int, args.shard.split("/"))
    rows = rows[i::n]
    if args.limit:
        rows = rows[: args.limit]

    dev = "cuda" if args.device == "auto" and torch.cuda.is_available() else (
        "cpu" if args.device == "auto" else args.device)
    dtype = torch.float16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.observer)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    obs = AutoModelForCausalLM.from_pretrained(args.observer, torch_dtype=dtype).to(dev).eval()
    perf = AutoModelForCausalLM.from_pretrained(args.performer, torch_dtype=dtype).to(dev).eval()

    # longest first keeps padding low; results are put back in input order
    order = sorted(range(len(rows)), key=lambda k: -len(rows[k]["text"]))
    feats = np.zeros((len(rows), len(FEATS)), dtype=np.float32)
    t0 = time.time()
    for b in range(0, len(order), args.batch_size):
        idx = order[b: b + args.batch_size]
        enc = tok([rows[k]["text"] for k in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len).to(dev)
        feats[idx] = score_batch(obs, perf, enc)
        done = b + len(idx)
        if (b // args.batch_size) % 100 == 0:
            el = time.time() - t0
            print(f"{done}/{len(rows)} {el / 60:.1f}m (eta {el / done * (len(rows) - done) / 60:.0f}m)",
                  flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, feats)
    json.dump([r["id"] for r in rows], open(out.with_suffix(".ids.json"), "w"))
    print(f"saved {feats.shape} to {out}; nan rows: {int(np.isnan(feats).any(1).sum())}")


if __name__ == "__main__":
    main()
