"""Fine-tune ProcessDetector for 3-way HWT / LGT / HLT classification.

Examples:
    # baseline (plain cross-entropy)
    python src/train.py --model FacebookAI/xlm-roberta-base --out runs/xlmr-base --grad-ckpt
    # + ordinal loss, + language-adversarial training (our method)
    python src/train.py --ordinal --adv 1.0 --out runs/xlmr-ord-adv --grad-ckpt
    # full model: + group-contrastive loss (batch of 9 = 3 whole groups)
    python src/train.py --ordinal --adv 1.0 --supcon 0.5 --batch-size 9 --out runs/full --grad-ckpt
    # leave one language out of training (simulates unseen es/ru)
    python src/train.py --exclude-langs zh --out runs/lolo-zh --grad-ckpt
    # quick sanity check
    python src/train.py --limit 2000 --epochs 1 --out runs/debug
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data import read_jsonl
from metrics import macro_f1, report
from model import ProcessDetector


def amp_dtype():
    """bf16 on Ampere+ GPUs; fp16 (with loss scaling) on T4/P100 such as Kaggle's."""
    if os.environ.get("AMP_DTYPE") == "fp16":  # force fp16, e.g. to test the T4 path
        return torch.float16
    # native bf16 needs compute capability >= 8.0 (Ampere); T4 (7.5) only emulates it
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_collate(tok, max_len, lang2id=None):
    def collate(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch])
        if lang2id is not None:
            enc["lang_ids"] = torch.tensor([lang2id.get(b["lang"], 0) for b in batch])
        return enc
    return collate


@torch.no_grad()
def predict_proba(model, rows, tok, max_len, batch_size, device, ord_mix=0.5):
    """Each text is encoded and scored on its own (padding only), as the rules require."""
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    loader = DataLoader([{"text": rows[i]["text"]} for i in order], batch_size=batch_size,
                        collate_fn=make_collate(tok, max_len))
    out = []
    for enc in loader:
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=device == "cuda"):
            res = model(**enc)
        out.append(model.probs(res, ord_mix).cpu().numpy())
    probs = np.concatenate(out)
    restored = np.empty_like(probs)
    restored[order] = probs
    return restored


class GroupBatchSampler:
    """Yields batches made of whole training groups (HWT, LGT, HLT of one source text)."""

    def __init__(self, rows, groups_per_batch, seed=42):
        self.by_group = {}
        for i, r in enumerate(rows):
            self.by_group.setdefault(r["group_id"], []).append(i)
        self.gids = sorted(self.by_group)
        self.gpb = groups_per_batch
        self.rng = random.Random(seed)

    def __iter__(self):
        gids = self.gids[:]
        self.rng.shuffle(gids)
        for k in range(0, len(gids), self.gpb):
            yield [i for g in gids[k:k + self.gpb] for i in self.by_group[g]]

    def __len__(self):
        return math.ceil(len(self.gids) / self.gpb)


def dann_lambda(progress, weight):
    """Standard DANN schedule: ramps the reversal strength from 0 to `weight`."""
    return weight * (2.0 / (1.0 + math.exp(-10 * progress)) - 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="runs/xlmr-base")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--eval-every", type=int, default=1000, help="optimizer steps")
    ap.add_argument("--ordinal", action="store_true", help="add ordinal (CORAL) loss")
    ap.add_argument("--ord-weight", type=float, default=0.5)
    ap.add_argument("--ord-mix", type=float, default=0.5, help="weight of ordinal probs at prediction")
    ap.add_argument("--adv", type=float, default=0.0, help="language-adversarial strength (0 = off)")
    ap.add_argument("--supcon", type=float, default=0.0,
                    help="group-contrastive loss weight (0 = off); batches become whole groups")
    ap.add_argument("--supcon-temp", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0, help="use only N training texts (debug)")
    ap.add_argument("--exclude-langs", default="", help="comma list, held out from training")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (8 GB GPUs)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (benchmark)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    train = read_jsonl(f"{args.splits}/train.jsonl")
    dev = read_jsonl(f"{args.splits}/dev.jsonl")
    excl = {l for l in args.exclude_langs.split(",") if l}
    train = [r for r in train if r["lang"] not in excl]
    random.shuffle(train)
    if args.limit:
        # keep whole groups so the group-contrastive loss always has pairs
        keep = []
        for r in train:
            if r["group_id"] not in keep:
                keep.append(r["group_id"])
            if len(keep) * 3 >= args.limit:
                break
        keep = set(keep)
        train = [r for r in train if r["group_id"] in keep]
        dev = dev[: max(600, args.limit // 5)]
    # language ids for the adversary: frequent training languages, rest -> "other" (id 0)
    freq = Counter(r["lang"] for r in train)
    lang2id = {"other": 0}
    for l, n in sorted(freq.items()):
        if n >= max(5, 0.01 * len(train)):
            lang2id[l] = len(lang2id)
    print(f"train={len(train)} dev={len(dev)} device={device} excluded={sorted(excl) or '-'} "
          f"ordinal={args.ordinal} adv={args.adv} supcon={args.supcon} langs={list(lang2id)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = ProcessDetector(args.model, n_langs=len(lang2id) if args.adv > 0 else 0,
                            use_ordinal=args.ordinal, use_supcon=args.supcon > 0).to(device)
    model.meta["lang2id"] = lang2id
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable()

    collate = make_collate(tok, args.max_len, lang2id)
    if args.supcon > 0:  # whole groups per batch: batch_size // 3 groups (3 texts each)
        sampler = GroupBatchSampler(train, max(1, args.batch_size // 3), args.seed)
        loader = DataLoader(train, batch_sampler=sampler, collate_fn=collate)
    else:
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    total_steps = math.ceil(len(loader) * args.epochs / args.grad_accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": args.lr},
                             {"params": head_params, "lr": args.head_lr}], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    def evaluate(tag):
        probs = predict_proba(model, dev, tok, args.max_len, args.batch_size * 2, device, args.ord_mix)
        pred = probs.argmax(-1)
        text, scores = report([r["label"] for r in dev], pred, [r["lang"] for r in dev])
        # checkpoint selection uses seen languages only, so held-out scores stay zero-shot
        seen = [i for i, r in enumerate(dev) if r["lang"] not in excl]
        scores["select_f1"] = macro_f1([dev[i]["label"] for i in seen], pred[seen])
        if excl:
            held = [i for i, r in enumerate(dev) if r["lang"] in excl]
            scores["heldout_f1"] = macro_f1([dev[i]["label"] for i in held], pred[held])
            text += f"\nSeen-language Macro-F1 (selection): {scores['select_f1']:.4f}" \
                    f"\nHeld-out {sorted(excl)} Macro-F1 (zero-shot): {scores['heldout_f1']:.4f}"
        print(f"\n== eval @ {tag} ==\n{text}\n", flush=True)
        model.train()
        return scores, probs

    # loss scaling is only needed for fp16; it is a no-op when disabled
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and amp_dtype() == torch.float16)
    print(f"mixed precision: {amp_dtype() if device == 'cuda' else 'off (cpu)'}")
    best, step, t0 = -1.0, 0, time.time()
    model.train()
    done = False
    while not done:
        for i, enc in enumerate(loader):
            enc = {k: v.to(device) for k, v in enc.items()}
            lam = dann_lambda(step / max(total_steps, 1), args.adv)
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=device == "cuda"):
                res = model(**enc, ord_weight=args.ord_weight, adv_lambda=lam,
                            supcon_weight=args.supcon, supcon_temp=args.supcon_temp)
            scaler.scale(res["loss"] / args.grad_accum).backward()
            if (i + 1) % args.grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                el = time.time() - t0
                parts = " ".join(f"{k}={v:.3f}" for k, v in res["parts"].items())
                print(f"step {step}/{total_steps} {parts} lam={lam:.2f} {el / 60:.1f}m "
                      f"(eta {el / step * (total_steps - step) / 60:.0f}m)", flush=True)
            if step % args.eval_every == 0 or step >= total_steps:
                scores, probs = evaluate(f"step {step}")
                if scores["select_f1"] > best:
                    best = scores["select_f1"]
                    model.save(out / "best", tok)
                    np.save(out / "dev_probs.npy", probs)
                    (out / "dev_scores.json").write_text(json.dumps(scores, indent=2))
                    print(f"saved new best ({best:.4f}) to {out / 'best'}")
            if step >= total_steps:
                done = True
                break
    print(f"done. best dev Macro-F1 (seen languages) = {best:.4f}")


if __name__ == "__main__":
    main()
