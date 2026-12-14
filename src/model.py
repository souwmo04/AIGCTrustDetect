"""ProcessDetector: multilingual encoder with three heads.

- cls head:  3-way cross-entropy over labels 0=HWT, 1=LGT, 2=HLT (official ids)
- ordinal head (optional): cumulative logits over LLM involvement HWT < HLT < LGT
- language head (optional): predicts the language through a gradient-reversal layer,
  pushing the encoder to drop language cues (language-adversarial training)
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

# official label id -> ordinal rank of LLM involvement
LABEL_TO_RANK = torch.tensor([0, 2, 1])  # HWT->0, LGT->2, HLT->1
RANK_TO_LABEL = [0, 2, 1]                 # rank 0->HWT, 1->HLT, 2->LGT


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class ProcessDetector(nn.Module):
    def __init__(self, encoder_name, n_langs=0, use_ordinal=False, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        h = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(h, 3)
        self.use_ordinal = use_ordinal
        if use_ordinal:
            # CORAL: one shared score, two ordered thresholds
            self.ord_score = nn.Linear(h, 1)
            self.ord_bias = nn.Parameter(torch.tensor([0.5, -0.5]))
        self.n_langs = n_langs
        if n_langs:
            self.lang_head = nn.Sequential(nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, n_langs))
        self.meta = {"encoder_name": encoder_name, "n_langs": n_langs, "use_ordinal": use_ordinal}

    def pool(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, labels=None, lang_ids=None,
                ord_weight=0.5, adv_lambda=0.0):
        z = self.drop(self.pool(input_ids, attention_mask))
        logits = self.cls_head(z)
        out = {"logits": logits}
        ord_logits = None
        if self.use_ordinal:
            ord_logits = self.ord_score(z) + self.ord_bias  # [B, 2]: P(rank>0), P(rank>1)
            out["ord_logits"] = ord_logits
        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            parts = {"ce": loss.item()}
            if self.use_ordinal:
                rank = LABEL_TO_RANK.to(labels.device)[labels]
                target = torch.stack([(rank > 0), (rank > 1)], 1).float()
                l_ord = F.binary_cross_entropy_with_logits(ord_logits.float(), target)
                loss = loss + ord_weight * l_ord
                parts["ord"] = l_ord.item()
            if self.n_langs and lang_ids is not None and adv_lambda > 0:
                lang_logits = self.lang_head(GradReverse.apply(z, adv_lambda))
                l_adv = F.cross_entropy(lang_logits, lang_ids)
                loss = loss + l_adv
                parts["adv"] = l_adv.item()
            out["loss"] = loss
            out["parts"] = parts
        return out

    @torch.no_grad()
    def probs(self, out, ord_mix=0.5):
        """Class probabilities in official label order; mixes in ordinal probs if available."""
        p = torch.softmax(out["logits"].float(), -1)
        if self.use_ordinal and ord_mix > 0:
            s = torch.sigmoid(out["ord_logits"].float())
            s1 = torch.minimum(s[:, 1], s[:, 0])  # keep P(rank>1) <= P(rank>0)
            by_rank = torch.stack([1 - s[:, 0], s[:, 0] - s1, s1], 1)
            p_ord = by_rank[:, RANK_TO_LABEL.index(0)], by_rank[:, RANK_TO_LABEL.index(1)], \
                by_rank[:, RANK_TO_LABEL.index(2)]
            p = (1 - ord_mix) * p + ord_mix * torch.stack(p_ord, 1)
        return p

    def save(self, path, tokenizer=None):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(path / "encoder")
        if tokenizer is not None:
            tokenizer.save_pretrained(path / "encoder")
        heads = {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}
        torch.save(heads, path / "heads.pt")
        (path / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, path):
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        model = cls(str(path / "encoder"), meta["n_langs"], meta["use_ordinal"])
        model.load_state_dict(torch.load(path / "heads.pt", map_location="cpu"), strict=False)
        model.meta["encoder_name"] = meta["encoder_name"]
        return model
