# -*- coding: utf-8 -*-
import hashlib
import math
import os
import os.path as osp
import re
from collections import defaultdict

import torch

from projection_debias import _normalize_vector, _orthonormalize


ASD_SCORE_GROUPS = ("shortcut", "uncertainty", "evidence")
ASD_SCORE_WEIGHTS = {
    "shortcut": 1.0,
    "uncertainty": 0.8,
    "evidence": 0.3,
}
ASD_PHRASE_MATCH_GROUPS = set(ASD_SCORE_GROUPS) | {"evidence_cap"}
ASD_MATCH_PRIORITY = ("evidence_cap", "evidence", "uncertainty", "shortcut")
ASD_MATCH_ALGO_VERSION = "priority_longest_v1"
ASD_MATCH_MODES = {"priority_longest", "legacy_token", "phrase_overlap", "legacy_phrase"}


def _split_line(line):
    line = str(line or "").strip().lstrip("\ufeff")
    if not line or line.startswith("#") or line.startswith("//"):
        return None
    if "#" in line:
        line = line.split("#", 1)[0].strip()
    if not line:
        return None
    parts = re.split(r"[\t,\uff0c\s]+", line)
    token = parts[0].strip()
    return token or None


def read_term_file(path, encoding="utf-8", min_token_len=1):
    terms = set()
    with open(path, "r", encoding=encoding, errors="ignore") as file_obj:
        for line in file_obj:
            token = _split_line(line)
            if token and len(token) >= min_token_len:
                terms.add(token)
    return terms


def iter_term_files(path):
    if osp.isdir(path):
        for root, _, filenames in os.walk(path):
            for filename in filenames:
                if filename.lower().endswith((".txt", ".dic", ".csv", ".tsv")):
                    yield osp.join(root, filename)
    elif osp.isfile(path):
        yield path


def load_terms_from_dir(path, encoding="utf-8", min_token_len=1):
    terms = set()
    for file_path in iter_term_files(path):
        terms.update(read_term_file(file_path, encoding=encoding, min_token_len=min_token_len))
    return terms


class ASDWeightedLexiconScorer:
    """Score-set lexicon scorer for anchor-score decoupled debiasing."""

    def __init__(self, score_lexicons, cap_lexicons=None, score_weights=None,
                 bias_scale=3.0, evidence_cap=0.45, match_mode="priority_longest"):
        self.score_lexicons = {
            group: set(score_lexicons.get(group, set()))
            for group in ASD_SCORE_GROUPS
        }
        self.cap_lexicons = {"evidence_cap": set((cap_lexicons or {}).get("evidence_cap", set()))}
        self.score_weights = dict(ASD_SCORE_WEIGHTS)
        if score_weights:
            self.score_weights.update(score_weights)
        self.bias_scale = float(bias_scale)
        self.evidence_cap = float(evidence_cap)
        if match_mode not in ASD_MATCH_MODES:
            raise ValueError(f"match_mode must be one of {sorted(ASD_MATCH_MODES)}")
        self.match_mode = match_mode
        self._score_cache = {}

    def is_empty(self):
        return all(not terms for terms in self.score_lexicons.values())

    def tokenize(self, text):
        if text is None:
            return []
        return [token for token in str(text).strip().split() if token]

    def _hits(self, text, tokens, terms, phrase_match=True):
        if not phrase_match:
            return sum(1 for token in tokens if token in terms)

        compact_text = str(text or "").replace(" ", "")
        if not compact_text:
            return 0

        compact_terms = []
        seen = set()
        for term in terms:
            compact_term = str(term or "").replace(" ", "")
            if len(compact_term) >= 2 and compact_term not in seen:
                seen.add(compact_term)
                compact_terms.append(compact_term)
        compact_terms.sort(key=len, reverse=True)

        occupied = [False] * len(compact_text)
        hits = 0
        for term in compact_terms:
            start = 0
            term_len = len(term)
            while True:
                index = compact_text.find(term, start)
                if index < 0:
                    break
                end = index + term_len
                if not any(occupied[index:end]):
                    for pos in range(index, end):
                        occupied[pos] = True
                    hits += 1
                start = index + 1
        return hits

    def _compact_terms(self, terms):
        compact_terms = []
        seen = set()
        for term in terms:
            compact_term = str(term or "").replace(" ", "")
            if len(compact_term) >= 2 and compact_term not in seen:
                seen.add(compact_term)
                compact_terms.append(compact_term)
        compact_terms.sort(key=len, reverse=True)
        return compact_terms

    def _priority_hits(self, text):
        """Longest non-overlapping phrase hits with cross-category priority.

        Evidence-cap/evidence/uncertainty spans are claimed before shortcut
        spans, so the same phrase cannot both protect and increase shortcut
        debias strength.
        """
        compact_text = str(text or "").replace(" ", "")
        hits = {group: 0 for group in ASD_MATCH_PRIORITY}
        if not compact_text:
            return hits

        occupied = [False] * len(compact_text)
        grouped_terms = {
            "shortcut": self.score_lexicons["shortcut"],
            "uncertainty": self.score_lexicons["uncertainty"],
            "evidence": self.score_lexicons["evidence"],
            "evidence_cap": self.cap_lexicons["evidence_cap"],
        }
        for group in ASD_MATCH_PRIORITY:
            for term in self._compact_terms(grouped_terms[group]):
                start = 0
                term_len = len(term)
                while True:
                    index = compact_text.find(term, start)
                    if index < 0:
                        break
                    end = index + term_len
                    if not any(occupied[index:end]):
                        for pos in range(index, end):
                            occupied[pos] = True
                        hits[group] += 1
                    start = index + 1
        return hits

    def _legacy_token_hits(self, tokens):
        hits = {group: 0 for group in ASD_MATCH_PRIORITY}
        for group in ASD_SCORE_GROUPS:
            hits[group] = self._hits("", tokens, self.score_lexicons[group], phrase_match=False)
        hits["evidence_cap"] = self._hits("", tokens, self.cap_lexicons["evidence_cap"], phrase_match=False)
        return hits

    def _phrase_overlap_hits(self, text, tokens):
        hits = {group: 0 for group in ASD_MATCH_PRIORITY}
        for group in ASD_SCORE_GROUPS:
            hits[group] = self._hits(text, tokens, self.score_lexicons[group], phrase_match=True)
        hits["evidence_cap"] = self._hits(text, tokens, self.cap_lexicons["evidence_cap"], phrase_match=True)
        return hits

    def _legacy_phrase_hits(self, text, tokens):
        compact_text = str(text or "").replace(" ", "")
        token_set = set(tokens)
        hits = {group: 0 for group in ASD_MATCH_PRIORITY}
        grouped_terms = {
            "shortcut": self.score_lexicons["shortcut"],
            "uncertainty": self.score_lexicons["uncertainty"],
            "evidence": self.score_lexicons["evidence"],
            "evidence_cap": self.cap_lexicons["evidence_cap"],
        }
        for group, terms in grouped_terms.items():
            token_hits = sum(1 for token in tokens if token in terms)
            phrase_hits = 0
            for term in terms:
                compact_term = str(term or "").replace(" ", "")
                if len(compact_term) >= 2 and term not in token_set and compact_term in compact_text:
                    phrase_hits += 1
            hits[group] = token_hits + phrase_hits
        return hits

    def score_text(self, text):
        cache_key = "" if text is None else str(text)
        if cache_key in self._score_cache:
            return self._score_cache[cache_key]

        tokens = self.tokenize(text)
        total = max(len(tokens), 1)
        features = {}
        weighted = 0.0
        if self.match_mode == "legacy_token":
            priority_hits = self._legacy_token_hits(tokens)
        elif self.match_mode == "phrase_overlap":
            priority_hits = self._phrase_overlap_hits(text, tokens)
        elif self.match_mode == "legacy_phrase":
            priority_hits = self._legacy_phrase_hits(text, tokens)
        else:
            priority_hits = self._priority_hits(text)
        for group in ASD_SCORE_GROUPS:
            hits = priority_hits.get(group, 0)
            ratio = min(1.0, hits / total)
            features[f"{group}_ratio"] = ratio
            weighted += self.score_weights.get(group, 1.0) * ratio

        cap_hits = priority_hits.get("evidence_cap", 0)
        cap_hit = 1.0 if cap_hits > 0 else 0.0
        features["evidence_cap_hit"] = cap_hit
        score = math.tanh(self.bias_scale * weighted) if weighted > 0.0 else 0.0
        if cap_hit:
            score = min(score, self.evidence_cap)
        result = (features, max(0.0, min(1.0, score)))
        self._score_cache[cache_key] = result
        return result

    def signature(self):
        digest = hashlib.sha1()
        digest.update(ASD_MATCH_ALGO_VERSION.encode("utf-8"))
        digest.update(self.match_mode.encode("utf-8"))
        digest.update(str(self.bias_scale).encode("utf-8"))
        digest.update(str(self.evidence_cap).encode("utf-8"))
        for group in ASD_SCORE_GROUPS:
            digest.update(group.encode("utf-8"))
            digest.update(str(self.score_weights.get(group, 1.0)).encode("utf-8"))
            for term in sorted(self.score_lexicons[group]):
                digest.update(term.encode("utf-8"))
        for term in sorted(self.cap_lexicons["evidence_cap"]):
            digest.update(term.encode("utf-8"))
        return digest.hexdigest()[:12]


class ASDProjectionDebiaser:
    """Anchor-score decoupled projection debiaser.

    Anchor terms define the projection subspace; score/cap terms decide how
    strongly each node should use that subspace.
    """

    def __init__(self, word2vec, anchor_lexicons, score_scorer, top_k=2, min_terms=20, eps=1e-12):
        self.word2vec = word2vec
        self.anchor_lexicons = {
            "shortcut_anchor": set(anchor_lexicons.get("shortcut_anchor", set()))
        }
        self.score_scorer = score_scorer
        self.top_k = int(top_k)
        self.min_terms = int(min_terms)
        self.eps = float(eps)
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.min_terms < 1:
            raise ValueError("min_terms must be >= 1")
        self.anchor_subspace = self._build_anchor_subspace()

    @property
    def lexical_feature_dim(self):
        return 1 + len(ASD_SCORE_GROUPS) + 1

    def _word_vector(self, term):
        if hasattr(self.word2vec, "word2idx") and term in self.word2vec.word2idx:
            index = self.word2vec.word2idx[term]
            return self.word2vec.embedding_matrix[index].detach().clone().float()
        embedding = getattr(self.word2vec, "embedding", None)
        if embedding is not None and hasattr(embedding, "wv") and term in embedding.wv:
            return torch.tensor(embedding.wv.get_vector(term, norm=True), dtype=torch.float)
        return None

    def _build_anchor_subspace(self):
        vectors = []
        seen = set()
        for term in self.anchor_lexicons["shortcut_anchor"]:
            if term in seen:
                continue
            seen.add(term)
            vector = self._word_vector(term)
            if vector is None:
                continue
            vector = _normalize_vector(vector, eps=self.eps)
            if vector is not None:
                vectors.append(vector)
        if len(vectors) < self.min_terms:
            return None

        matrix = torch.stack(vectors, dim=0).float()
        candidates = []
        mean_direction = _normalize_vector(matrix.mean(dim=0), eps=self.eps)
        if mean_direction is not None:
            candidates.append(mean_direction)
        if self.top_k > len(candidates) and matrix.shape[0] > 1:
            try:
                _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
                candidates.extend(vh)
            except RuntimeError:
                pass
        return _orthonormalize(candidates, self.top_k, eps=self.eps)

    def projection_and_features(self, text, embedding):
        features, score = self.score_scorer.score_text(text)
        x = embedding.float()
        total_projection = torch.zeros_like(x)
        if self.anchor_subspace is not None and score > 0.0:
            u = self.anchor_subspace.to(device=x.device, dtype=x.dtype)
            projection = x.matmul(u.t()).matmul(u)
            total_projection = float(score) * projection

        lexical_features = [float(score)]
        for group in ASD_SCORE_GROUPS:
            lexical_features.append(float(features.get(f"{group}_ratio", 0.0)))
        lexical_features.append(float(features.get("evidence_cap_hit", 0.0)))
        return total_projection, float(score), torch.tensor(lexical_features, dtype=torch.float)

    def signature(self):
        digest = hashlib.sha1()
        digest.update(self.score_scorer.signature().encode("utf-8"))
        digest.update(str(self.top_k).encode("utf-8"))
        digest.update(str(self.min_terms).encode("utf-8"))
        for term in sorted(self.anchor_lexicons["shortcut_anchor"]):
            digest.update(term.encode("utf-8"))
        if self.anchor_subspace is None:
            digest.update(b"none")
        else:
            digest.update(str(tuple(self.anchor_subspace.shape)).encode("utf-8"))
            digest.update(self.anchor_subspace.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()[:12]


def load_asd_lexicons(root_dir, encoding="utf-8", min_token_len=1):
    anchor_dir = osp.join(root_dir, "anchor")
    score_dir = osp.join(root_dir, "score")
    cap_dir = osp.join(root_dir, "cap")
    anchor_lexicons = {
        "shortcut_anchor": load_terms_from_dir(anchor_dir, encoding=encoding, min_token_len=min_token_len)
    }
    score_lexicons = {}
    for group in ASD_SCORE_GROUPS:
        score_lexicons[group] = load_terms_from_dir(
            osp.join(score_dir, f"{group}_score.txt"),
            encoding=encoding,
            min_token_len=min_token_len,
        )
        if not score_lexicons[group]:
            score_lexicons[group] = load_terms_from_dir(
                osp.join(score_dir, group),
                encoding=encoding,
                min_token_len=min_token_len,
            )
    cap_lexicons = {
        "evidence_cap": load_terms_from_dir(
            osp.join(cap_dir, "evidence_cap.txt"),
            encoding=encoding,
            min_token_len=min_token_len,
        )
    }
    return anchor_lexicons, score_lexicons, cap_lexicons
