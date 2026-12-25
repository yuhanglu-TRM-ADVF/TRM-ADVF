# -*- coding: utf-8 -*-
import hashlib
import math

import torch

from lexicon_debias import CATEGORIES, CATEGORY_WEIGHTS


PROJECTION_GROUPS = {
    "affect": ("positive", "negative", "emotion", "subjective"),
    "cue": ("negation", "question", "rumor_cue"),
}


def _normalize_vector(vector, eps=1e-12):
    norm = torch.norm(vector)
    if norm <= eps:
        return None
    return vector / norm


def _orthonormalize(candidates, max_directions, eps=1e-12):
    directions = []
    for candidate in candidates:
        direction = candidate.clone().float()
        for previous in directions:
            direction = direction - torch.dot(direction, previous) * previous
        direction = _normalize_vector(direction, eps=eps)
        if direction is not None:
            directions.append(direction)
        if len(directions) == max_directions:
            break
    if not directions:
        return None
    return torch.stack(directions, dim=0)


class LexiconProjectionDebiaser:
    def __init__(self, word2vec, lexicon_scorer, alpha_text=0.1, top_k=2, min_terms=20, eps=1e-12):
        self.word2vec = word2vec
        self.lexicon_scorer = lexicon_scorer
        self.alpha_text = float(alpha_text)
        self.top_k = int(top_k)
        self.min_terms = int(min_terms)
        self.eps = float(eps)
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.min_terms < 1:
            raise ValueError("min_terms must be >= 1")
        self.subspaces = self._build_subspaces()

    def _word_vector(self, term):
        if hasattr(self.word2vec, "word2idx") and term in self.word2vec.word2idx:
            index = self.word2vec.word2idx[term]
            return self.word2vec.embedding_matrix[index].detach().clone().float()
        embedding = getattr(self.word2vec, "embedding", None)
        if embedding is not None and hasattr(embedding, "wv") and term in embedding.wv:
            return torch.tensor(embedding.wv.get_vector(term, norm=True), dtype=torch.float)
        return None

    def _collect_group_vectors(self, categories):
        seen_terms = set()
        vectors = []
        for category in categories:
            if category not in CATEGORIES:
                continue
            for term in self.lexicon_scorer.lexicons.get(category, set()):
                if term in seen_terms:
                    continue
                seen_terms.add(term)
                vector = self._word_vector(term)
                if vector is None:
                    continue
                vector = _normalize_vector(vector, eps=self.eps)
                if vector is not None:
                    vectors.append(vector)
        return vectors

    def _build_group_subspace(self, categories):
        vectors = self._collect_group_vectors(categories)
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

    def _build_subspaces(self):
        subspaces = {}
        for group_name, categories in PROJECTION_GROUPS.items():
            subspaces[group_name] = self._build_group_subspace(categories)
        return subspaces

    def _group_score(self, features, categories):
        weighted = 0.0
        for category in categories:
            ratio = features.get(f"{category}_ratio", 0.0)
            weighted += CATEGORY_WEIGHTS.get(category, 1.0) * ratio
        if weighted <= 0:
            return 0.0
        return max(0.0, min(1.0, math.tanh(self.lexicon_scorer.bias_scale * weighted)))

    def debias_text_embedding(self, text, embedding):
        features, global_score = self.lexicon_scorer.score_text(text)
        x = embedding.float()
        for group_name, categories in PROJECTION_GROUPS.items():
            subspace = self.subspaces.get(group_name)
            if subspace is None:
                continue
            group_score = self._group_score(features, categories)
            if group_score <= 0:
                continue
            u = subspace.to(device=x.device, dtype=x.dtype)
            projection = x.matmul(u.t()).matmul(u)
            x = x - self.alpha_text * group_score * projection
        return x, global_score

    def signature(self):
        digest = hashlib.sha1()
        digest.update(self.lexicon_scorer.signature().encode("utf-8"))
        digest.update(str(self.alpha_text).encode("utf-8"))
        digest.update(str(self.top_k).encode("utf-8"))
        digest.update(str(self.min_terms).encode("utf-8"))
        for group_name in sorted(self.subspaces):
            digest.update(group_name.encode("utf-8"))
            subspace = self.subspaces[group_name]
            if subspace is None:
                digest.update(b"none")
            else:
                digest.update(str(tuple(subspace.shape)).encode("utf-8"))
                digest.update(subspace.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()[:12]
