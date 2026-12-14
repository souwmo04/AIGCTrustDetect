"""Fine-tune a multilingual encoder for 3-way HWT / LGT / HLT classification.

Examples:
    # full run (RTX 4060 8 GB: base models fit at 512 tokens, batch 8, bf16)
    python src/train.py --model FacebookAI/xlm-roberta-base --out runs/xlmr-base

    # quick sanity check
    python src/train.py --limit 3000 --epochs 1 --out runs/debug

    # simulate unseen-language testing (es/ru have no training data):
    python src/train.py --exclude-langs zh --out runs/no-zh
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import read_jsonl
from metrics import report


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_collate(tok, max_len):
    def collate(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch])
        return enc
    return collate


@torch.no_grad()
def predict_proba(model, rows, tok, max_len, batch_size, device):
    model.eval()
    # sort by length for faster batching, then restore order
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    loader = DataLoader([{"text": rows[i]["text"]} for i in order], batch_size=batch_size,
                        collate_fn=make_collate(tok, max_len))
    out = []
    for enc in loader:
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    probs = np.concatenate(out)
    restored = np.empty_like(probs)
    restored[order] = probs
    return restored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="runs/xlmr-base")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--eval-every", type=int, default=1000, help="optimizer steps")
    ap.add_argument("--limit", type=int, default=0, help="use only N training texts (debug)")
    ap.add_argument("--exclude-langs", default="", help="comma list, held out from training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="gradient checkpointing: saves GPU memory (avoid 8 GB spill)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (benchmark)")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = read_jsonl(f"{args.splits}/train.jsonl")
    dev = read_jsonl(f"{args.splits}/dev.jsonl")
    excl = {l for l in args.exclude_langs.split(",") if l}
    train = [r for r in train if r["lang"] not in excl]
    random.shuffle(train)
    if args.limit:
        train = train[: args.limit]
        dev = dev[: max(600, args.limit // 5)]
    print(f"train={len(train)} dev={len(dev)} device={device} excluded={sorted(excl) or '-'}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label={0: "HWT", 1: "LGT", 2: "HLT"},
        label2id={"HWT": 0, "LGT": 1, "HLT": 2}).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        collate_fn=make_collate(tok, args.max_len))
    total_steps = math.ceil(len(loader) * args.epochs / args.grad_accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    def evaluate(tag):
        probs = predict_proba(model, dev, tok, args.max_len, args.batch_size * 2, device)
        text, scores = report([r["label"] for r in dev], probs.argmax(-1), [r["lang"] for r in dev])
        print(f"\n== eval @ {tag} ==\n{text}\n", flush=True)
        model.train()
        return scores, probs

    best, step, t0 = -1.0, 0, time.time()
    model.train()
    done = False
    epoch = 0
    while not done:
        for i, enc in enumerate(loader):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(**enc).loss / args.grad_accum
            loss.backward()
            if (i + 1) % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                el = time.time() - t0
                print(f"step {step}/{total_steps} loss {loss.item() * args.grad_accum:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {el / 60:.1f}m "
                      f"(eta {el / step * (total_steps - step) / 60:.0f}m)", flush=True)
            if step % args.eval_every == 0 or step >= total_steps:
                scores, probs = evaluate(f"step {step}")
                if scores["macro_f1"] > best:
                    best = scores["macro_f1"]
                    model.save_pretrained(out / "best")
                    tok.save_pretrained(out / "best")
                    np.save(out / "dev_probs.npy", probs)
                    (out / "dev_scores.json").write_text(json.dumps(scores, indent=2))
                    print(f"saved new best ({best:.4f}) to {out / 'best'}")
            if step >= total_steps:
                done = True
                break
        epoch += 1
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"done. best dev Macro-F1 = {best:.4f}")


if __name__ == "__main__":
    main()
