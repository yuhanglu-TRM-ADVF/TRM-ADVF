# -*- coding: utf-8 -*-
import os
import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F


EVIDENCE_GROUPS = ("evidence", "uncertainty", "rumor_judgement")
EVIDENCE_FILES = {
    "evidence": "evidence.tsv",
    "uncertainty": "uncertainty.tsv",
    "rumor_judgement": "rumor_judgement.tsv",
}


def _split_term(line):
    line = line.strip()
    if not line:
        return None
    parts = line.split("\t")
    term = parts[0].strip()
    if not term or term.lower() == "term":
        return None
    return term


def _load_terms(path, encoding="utf-8", min_len=1):
    terms = set()
    if not osp.exists(path):
        return terms
    with open(path, "r", encoding=encoding, errors="ignore") as f:
        for line in f:
            term = _split_term(line)
            if term and len(term.replace(" ", "")) >= min_len:
                terms.add(term)
    return terms


class EvidenceLexiconScorer:
    def __init__(self, lexicon_dir, encoding="utf-8", min_term_len=1):
        self.lexicon_dir = lexicon_dir
        self.encoding = encoding
        self.min_term_len = int(min_term_len)
        self.lexicons = {
            group: _load_terms(osp.join(lexicon_dir, filename), encoding=encoding, min_len=min_term_len)
            for group, filename in EVIDENCE_FILES.items()
        }
        if all(len(terms) == 0 for terms in self.lexicons.values()):
            expected = ", ".join(EVIDENCE_FILES.values())
            raise RuntimeError(f"No evidence readout lexicon terms were loaded from {lexicon_dir}. Expected: {expected}")

    @property
    def feature_dim(self):
        return len(EVIDENCE_GROUPS)

    def signature(self):
        import hashlib

        digest = hashlib.sha1()
        digest.update(b"evidence_readout_scorer_v1")
        digest.update(str(self.min_term_len).encode("utf-8"))
        for group in EVIDENCE_GROUPS:
            digest.update(group.encode("utf-8"))
            for term in sorted(self.lexicons.get(group, ())):
                digest.update(term.encode("utf-8"))
        return digest.hexdigest()[:12]

    def score_text(self, text):
        raw_text = "" if text is None else str(text)
        compact_text = raw_text.replace(" ", "")
        token_set = set(token for token in raw_text.split() if token)
        scores = []
        for group in EVIDENCE_GROUPS:
            hits = 0
            for term in self.lexicons.get(group, ()):
                compact_term = term.replace(" ", "")
                if term in token_set or (compact_term and compact_term in compact_text):
                    hits += 1
            scores.append(min(float(hits), 5.0) / 5.0)
        return torch.tensor(scores, dtype=torch.float)


class EvidenceReadout(nn.Module):
    def __init__(
            self,
            d_model,
            evidence_weight=1.0,
            uncertainty_weight=0.7,
            rumor_weight=0.5,
            temperature=1.0,
            gamma_max=0.1,
            gamma_init=-5.0,
            dropout=0.1):
        super().__init__()
        self.register_buffer(
            "feature_weights",
            torch.tensor([evidence_weight, uncertainty_weight, rumor_weight], dtype=torch.float),
        )
        self.temperature = max(float(temperature), 1e-6)
        self.gamma_max = float(gamma_max)
        self.gamma_param = nn.Parameter(torch.tensor(float(gamma_init)))
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def gamma(self):
        return self.gamma_max * torch.sigmoid(self.gamma_param)

    def forward(self, node_embeddings, evidence_features, attention_mask=None, return_stats=False):
        scores = torch.matmul(evidence_features.float(), self.feature_weights.to(evidence_features.device))
        batch_size, seq_len = scores.shape
        comment_mask = torch.ones((batch_size, seq_len), dtype=torch.bool, device=scores.device)
        comment_mask[:, 0] = False
        if attention_mask is not None:
            comment_mask = comment_mask & (~attention_mask)
        active_mask = comment_mask & (scores > 0)
        has_active = active_mask.any(dim=1)

        logits = scores / self.temperature
        logits = logits.masked_fill(~active_mask, -1e4)
        weights = F.softmax(logits, dim=1)
        weights = weights * has_active.float().unsqueeze(1)

        pooled = torch.bmm(weights.unsqueeze(1), node_embeddings).squeeze(1)
        pooled = self.dropout(self.proj(pooled))
        pooled = pooled * has_active.float().unsqueeze(1)

        if not return_stats:
            return pooled

        with torch.no_grad():
            denom = has_active.float().sum().clamp_min(1.0)
            active_sample_ratio = has_active.float().mean()
            active_comments = active_mask.float().sum(dim=1)
            max_attention = weights.max(dim=1).values[has_active].mean() if has_active.any() else weights.sum() * 0.0
            stats = {
                "active_sample_ratio": float(active_sample_ratio.detach().cpu()),
                "avg_active_comments": float((active_comments * has_active.float()).sum().detach().cpu() / denom.detach().cpu()),
                "max_attention": float(max_attention.detach().cpu()),
                "gamma": float(self.gamma().detach().cpu()),
            }
        return pooled, stats
