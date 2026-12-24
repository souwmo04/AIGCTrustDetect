"""Fine-tune a decoder LLM (default Qwen3.5-4B-Base) as a 3-way classifier with (Q)LoRA.

Each text is classified alone: the model reads the text and a linear head on the last token
predicts HWT / LGT / HLT. Only official training data is used.

Train (laptop, 8 GB):
    python src/train_llm.py --out runs/qwen35-4b --load-4bit --max-len 512 --groups 6000
Benchmark speed only:
    python src/train_llm.py --out runs/bench-llm --load-4bit --max-steps 20 --no-eval
Predict a test file with a trained adapter:
    python src/train_llm.py --predict data/testp1.json --adapter runs/qwen35-4b/best \
        --out-pred submissions/p1-qwen/prediction.json --load-4bit
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from data import load_json, read_jsonl
from metrics import macro_f1, report

LABELS = ["HWT", "LGT", "HLT"]


def load_model(name, load_4bit, lora_r, adapter=None, trainable=False):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # last position is always a real token
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(name)
    id2label = dict(enumerate(LABELS))
    # Qwen3.5 has a composite config: the classifier reads the nested text config
    for c in [config, getattr(config, "text_config", None)]:
        if c is not None:
            c.num_labels, c.id2label, c.label2id = 3, id2label, {v: k for k, v in id2label.items()}
            c.pad_token_id = tok.pad_token_id
    kw = dict(config=config, dtype=torch.bfloat16)
    if load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    if config.model_type == "gemma3":
        # Text-only use of the multimodal Gemma 3: skip the image-token mask, which wants
        # token_type_ids in training and torch>=2.6. Without images the plain causal mask is exact.
        import transformers.models.gemma3.modeling_gemma3 as g3
        import inspect
        _orig = g3.create_causal_mask_mapping
        _sig = inspect.signature(_orig)

        def _text_only(*a, **k):
            b = _sig.bind(*a, **k)
            b.arguments["token_type_ids"], b.arguments["is_training"] = None, False
            return _orig(*b.args, **b.kwargs)
        g3.create_causal_mask_mapping = _text_only
    model = AutoModelForSequenceClassification.from_pretrained(name, **kw)
    model.config.pad_token_id = tok.pad_token_id
    if not load_4bit:
        model.cuda()
    if adapter and not trainable:
        model = PeftModel.from_pretrained(model, adapter)
        return tok, model
    if load_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
    cfg = LoraConfig(task_type="SEQ_CLS", r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                     target_modules="all-linear", modules_to_save=["score"])
    if adapter:  # continue training an existing adapter
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return tok, model


def batches(rows, tok, max_len, bs, shuffle, seed=0, pairs=False):
    idx = list(range(len(rows)))
    if shuffle and pairs:
        # minimal-pair batches: a group's texts (e.g. a human text and its own LLM-refined
        # version) sit side by side in one batch, so topic cannot separate them
        by_g = {}
        for i, r in enumerate(rows):
            by_g.setdefault(r["group_id"], []).append(i)
        gs = list(by_g)
        random.Random(seed).shuffle(gs)
        idx = [i for g in gs for i in by_g[g]]
    elif shuffle:
        random.Random(seed).shuffle(idx)

    def collate(ix):
        enc = tok([rows[i]["text"] for i in ix], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([rows[i].get("label", 0) for i in ix])
        enc.pop("token_type_ids", None)
        return enc
    return DataLoader([idx[i:i + bs] for i in range(0, len(idx), bs)], batch_size=None,
                      collate_fn=collate)


@torch.no_grad()
def score(model, tok, rows, max_len, bs):
    model.eval()
    out = []
    for b in batches(rows, tok, max_len, bs, shuffle=False):
        b = {k: v.cuda() for k, v in b.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**b).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    model.train()
    return np.concatenate(out)


def score_windows(model, tok, rows, max_len, bs, n_windows, return_windows=False):
    """Score up to n_windows evenly spread max_len-token windows per text; average the probs.
    Texts that fit in one window are scored once, so short texts are unaffected."""
    pieces, owner = [], []
    for i, r in enumerate(rows):
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        n = len(ids)
        if n <= max_len or n_windows <= 1:
            starts = [0]
        else:
            k = min(n_windows, -(-n // max_len))
            starts = [round(j * (n - max_len) / (k - 1)) for j in range(k)]
        for st in starts:
            pieces.append({"text": tok.decode(ids[st:st + max_len])})
            owner.append(i)
    P = score(model, tok, pieces, max_len, bs)
    owner = np.array(owner)
    avg = np.stack([P[owner == i].mean(0) for i in range(len(rows))])
    return (avg, P, owner) if return_windows else avg


def subsample_groups(rows, n_groups, seed, offset=0):
    gids = sorted({r["group_id"] for r in rows})
    random.Random(seed).shuffle(gids)
    keep = set(gids[offset:offset + n_groups])
    return [r for r in rows if r["group_id"] in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B-Base")
    ap.add_argument("--out", default="runs/qwen35-4b")
    ap.add_argument("--train", default="data/splits/train.jsonl")
    ap.add_argument("--dev", default="data/splits/dev.jsonl")
    ap.add_argument("--groups", type=int, default=0, help="train on this many groups (0 = all)")
    ap.add_argument("--group-offset", type=int, default=0,
                    help="skip this many shuffled groups (train a second model on unseen groups)")
    ap.add_argument("--group-seed", type=int, default=42, help="seed for the group shuffle")
    ap.add_argument("--exclude-langs", default="",
                    help="comma list: drop these languages from training and from checkpoint selection (LOLO)")
    ap.add_argument("--only-labels", default="",
                    help="comma list of label ids to train on, e.g. 0,2 for an HWT-vs-HLT specialist")
    ap.add_argument("--pair-batches", action="store_true",
                    help="put each group's texts in the same batch (minimal pairs)")
    ap.add_argument("--init-adapter", default="", help="continue training this adapter")
    ap.add_argument("--min-tokens", type=int, default=0,
                    help="keep only training texts longer than this many tokens ...")
    ap.add_argument("--keep-short", type=int, default=0, help="... plus this many random shorter ones")
    ap.add_argument("--dev-limit", type=int, default=1200, help="dev rows for periodic eval")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--optim8bit", action="store_true", help="paged 8-bit AdamW")
    ap.add_argument("--eval-every", type=int, default=300, help="optimizer steps")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict", default="", help="test .json/.jsonl to predict (skips training)")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out-pred", default="")
    ap.add_argument("--windows", type=int, default=1,
                    help="predict: average over up to this many max_len windows per long text")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.predict:
        tok, model = load_model(args.model, args.load_4bit, args.lora_r, adapter=args.adapter)
        rows = read_jsonl(args.predict) if args.predict.endswith(".jsonl") else load_json(args.predict)
        t0 = time.time()
        P, Pw, owner = score_windows(model, tok, rows, args.max_len, args.batch_size * 2, args.windows,
                                     return_windows=True)
        pred = P.argmax(1)
        out = Path(args.out_pred)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out.with_suffix(".probs.npy"), P)
        np.savez(out.with_suffix(".windows.npz"), P=Pw, owner=owner)
        json.dump([{"id": r["id"], "label": int(p)} for r, p in zip(rows, pred)], open(out, "w"))
        print(f"wrote {len(rows)} predictions to {out} in {time.time() - t0:.0f}s; "
              f"counts {np.bincount(pred, minlength=3).tolist()}")
        if "label" in rows[0]:
            print(f"Macro-F1 {macro_f1([r['label'] for r in rows], pred):.4f}")
        return

    train = read_jsonl(args.train)
    held = set(filter(None, args.exclude_langs.split(",")))
    if held:  # leave-one-language-out: filter before subsampling so run sizes match
        train = [r for r in train if r["lang"] not in held]
        print(f"excluding languages {sorted(held)} from training")
    keep_labels = [int(x) for x in args.only_labels.split(",") if x]
    if args.groups:
        train = subsample_groups(train, args.groups, args.group_seed, args.group_offset)
    if args.min_tokens:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(args.model)
        n = [len(x) for x in tk([r["text"] for r in train], add_special_tokens=False)["input_ids"]]
        long_ = [r for r, k in zip(train, n) if k > args.min_tokens]
        short = [r for r, k in zip(train, n) if k <= args.min_tokens]
        train = long_ + random.Random(args.seed).sample(short, min(args.keep_short, len(short)))
        print(f"long-text training: {len(long_)} texts > {args.min_tokens} tokens + {len(train) - len(long_)} shorter")
    if keep_labels:
        train = [r for r in train if r["label"] in keep_labels]
        print(f"training only on labels {keep_labels}")
    dev = read_jsonl(args.dev)
    dev_sel = [r for r in dev if r["lang"] not in held and (not keep_labels or r["label"] in keep_labels)]  # never pick the checkpoint on a held-out language
    dev_eval = [dev_sel[i] for i in sorted(random.Random(0).sample(range(len(dev_sel)), min(args.dev_limit, len(dev_sel))))]
    print(f"train texts {len(train)}  dev texts {len(dev)} (periodic eval on {len(dev_eval)})")

    tok, model = load_model(args.model, args.load_4bit, args.lora_r,
                            adapter=args.init_adapter or None, trainable=True)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optim8bit:  # 8-bit paged AdamW: ~4x less optimizer memory (for the 9B model on 8 GB)
        import bitsandbytes as bnb
        opt = bnb.optim.PagedAdamW8bit(params, lr=args.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / args.batch_size / args.grad_accum)
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"optimizer steps {total} (effective batch {args.batch_size * args.grad_accum})")

    model.train()
    step, micro, best, t0, run_loss = 0, 0, -1.0, time.time(), 0.0
    epoch = 0
    while step < total:
        for b in batches(train, tok, args.max_len, args.batch_size, shuffle=True, seed=args.seed + epoch,
                         pairs=args.pair_batches):
            b = {k: v.cuda() for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**b).loss / args.grad_accum
            loss.backward()
            run_loss += loss.item()
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                el = time.time() - t0
                mem = torch.cuda.max_memory_allocated() / 2**30
                print(f"step {step}/{total} loss={run_loss / 10:.4f} {el / 60:.1f}m "
                      f"({el / step:.2f}s/step, eta {(total - step) * el / step / 60:.0f}m) mem {mem:.1f}G", flush=True)
                run_loss = 0.0
            if not args.no_eval and (step % args.eval_every == 0 or step == total):
                P = score(model, tok, dev_eval, args.max_len, args.batch_size * 2)
                if keep_labels:  # specialist: choose among its own labels, score on them only
                    from sklearn.metrics import f1_score
                    pr = np.array(keep_labels)[P[:, keep_labels].argmax(1)]
                    f1 = f1_score([r["label"] for r in dev_eval], pr, labels=keep_labels, average="macro")
                else:
                    f1 = macro_f1([r["label"] for r in dev_eval], P.argmax(1))
                print(f"  eval step {step}: dev-subset Macro-F1 {f1:.4f}", flush=True)
                if f1 > best:
                    best = f1
                    model.save_pretrained(out / "best")
                    tok.save_pretrained(out / "best")
                    print(f"  saved new best to {out / 'best'}", flush=True)
            if step >= total:
                break
        epoch += 1

    if args.no_eval:
        print(f"benchmark done: {step} steps in {(time.time() - t0) / 60:.1f}m")
        return
    from peft import PeftModel
    print("scoring full dev with the best adapter")
    del model, opt, sched, params  # the optimizer keeps the weights alive; free them before reloading
    import gc; gc.collect()
    torch.cuda.empty_cache()
    tok, model = load_model(args.model, args.load_4bit, args.lora_r, adapter=str(out / "best"))
    P = score(model, tok, dev, args.max_len, args.batch_size * 2)
    np.save(out / "dev_probs.npy", P)
    y = [r["label"] for r in dev]
    print(report(y, P.argmax(1), [r["lang"] for r in dev]))
    json.dump({"dev_macro_f1": float(macro_f1(y, P.argmax(1))), "args": vars(args)},
              open(out / "dev_scores.json", "w"), indent=2)


if __name__ == "__main__":
    main()
