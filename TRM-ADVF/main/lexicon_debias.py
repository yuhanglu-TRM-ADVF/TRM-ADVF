# -*- coding: utf-8 -*-
import hashlib
import math
import os
import os.path as osp
import re
from collections import defaultdict


CATEGORIES = (
    "positive",
    "negative",
    "emotion",
    "negation",
    "question",
    "rumor_cue",
    "subjective",
)

PHRASE_MATCH_CATEGORIES = {"negation", "question", "rumor_cue"}

CATEGORY_WEIGHTS = {
    "positive": 0.8,
    "negative": 1.0,
    "emotion": 0.8,
    "negation": 1.0,
    "question": 1.0,
    "rumor_cue": 1.2,
    "subjective": 0.7,
}

CATEGORY_FILENAME_HINTS = {
    "positive": (
        "positive",
        "pos",
        "ntusd-positive",
        "\u6b63\u9762",
        "\u6b63\u5411",
        "\u8912\u4e49",
    ),
    "negative": (
        "negative",
        "neg",
        "ntusd-negative",
        "\u8d1f\u9762",
        "\u8d1f\u5411",
        "\u8d2c\u4e49",
    ),
    "emotion": (
        "emotion",
        "sentiment",
        "\u60c5\u7eea",
        "\u60c5\u611f",
        "\u611f\u60c5",
        "dutir",
    ),
    "negation": (
        "negation",
        "deny",
        "denial",
        "\u5426\u5b9a",
        "\u5426\u8ba4",
    ),
    "question": (
        "question",
        "query",
        "\u7591\u95ee",
        "\u8d28\u7591",
        "\u6c42\u8bc1",
    ),
    "rumor_cue": (
        "rumor",
        "cue",
        "\u8c23\u8a00",
        "\u8f9f\u8c23",
        "\u4f20\u8a00",
        "\u7f51\u4f20",
    ),
    "subjective": (
        "subject",
        "subjective",
        "\u4e3b\u89c2",
    ),
}


def _split_line(line):
    line = line.strip().lstrip("\ufeff")
    if not line or line.startswith("#") or line.startswith("//"):
        return None
    if "#" in line:
        line = line.split("#", 1)[0].strip()
    if not line:
        return None
    parts = re.split(r"[\t,\uff0c\s]+", line)
    token = parts[0].strip()
    return token or None


def read_lexicon_file(path, encoding="utf-8", min_token_len=1):
    terms = set()
    with open(path, "r", encoding=encoding, errors="ignore") as file_obj:
        for line in file_obj:
            token = _split_line(line)
            if token and len(token) >= min_token_len:
                terms.add(token)
    return terms


def _as_path_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _iter_files(path):
    if osp.isdir(path):
        for root, _, filenames in os.walk(path):
            for filename in filenames:
                if filename.lower().endswith((".txt", ".dic", ".csv", ".tsv")):
                    yield osp.join(root, filename)
    elif osp.isfile(path):
        yield path


def load_lexicons_from_paths(category_paths, encoding="utf-8", min_token_len=1):
    lexicons = {category: set() for category in CATEGORIES}
    for category, paths in category_paths.items():
        if category not in lexicons:
            raise ValueError(f"Unknown lexicon category: {category}")
        for path in _as_path_list(paths):
            for file_path in _iter_files(path):
                lexicons[category].update(read_lexicon_file(file_path, encoding, min_token_len))
    return lexicons


def infer_category_from_filename(path, unknown_category="emotion"):
    name = osp.basename(path).lower()
    for category, hints in CATEGORY_FILENAME_HINTS.items():
        if any(hint.lower() in name for hint in hints):
            return category
    return unknown_category


def load_lexicons_from_dir(root_dir, encoding="utf-8", min_token_len=1, unknown_category="emotion"):
    category_paths = defaultdict(list)
    for file_path in _iter_files(root_dir):
        category = infer_category_from_filename(file_path, unknown_category)
        if category:
            category_paths[category].append(file_path)
    return load_lexicons_from_paths(category_paths, encoding, min_token_len)


class LexiconBiasScorer:
    def __init__(self, lexicons, category_weights=None, bias_scale=3.0):
        self.lexicons = {category: set(lexicons.get(category, set())) for category in CATEGORIES}
        self.category_weights = dict(CATEGORY_WEIGHTS)
        if category_weights:
            self.category_weights.update(category_weights)
        self.bias_scale = float(bias_scale)
        self._score_cache = {}

    @classmethod
    def from_paths(cls, category_paths, encoding="utf-8", min_token_len=1, category_weights=None, bias_scale=3.0):
        lexicons = load_lexicons_from_paths(category_paths, encoding, min_token_len)
        return cls(lexicons, category_weights=category_weights, bias_scale=bias_scale)

    @classmethod
    def from_dir(cls, root_dir, encoding="utf-8", min_token_len=1, unknown_category="emotion",
                 category_weights=None, bias_scale=3.0):
        lexicons = load_lexicons_from_dir(root_dir, encoding, min_token_len, unknown_category)
        return cls(lexicons, category_weights=category_weights, bias_scale=bias_scale)

    def is_empty(self):
        return all(len(terms) == 0 for terms in self.lexicons.values())

    def tokenize(self, text):
        if text is None:
            return []
        text = str(text).strip()
        if not text:
            return []
        return [token for token in text.split() if token]

    def _category_hits(self, text, tokens, category):
        terms = self.lexicons[category]
        token_hits = sum(1 for token in tokens if token in terms)
        if category not in PHRASE_MATCH_CATEGORIES:
            return token_hits

        phrase_hits = 0
        compact_text = str(text).replace(" ", "")
        token_set = set(tokens)
        for term in terms:
            compact_term = term.replace(" ", "")
            if len(compact_term) >= 2 and term not in token_set and compact_term in compact_text:
                phrase_hits += 1
        return token_hits + phrase_hits

    def score_text(self, text):
        cache_key = "" if text is None else str(text)
        if cache_key in self._score_cache:
            return self._score_cache[cache_key]

        tokens = self.tokenize(text)
        total = max(len(tokens), 1)
        features = {}
        weighted = 0.0
        for category in CATEGORIES:
            hits = self._category_hits(text, tokens, category)
            ratio = min(1.0, hits / total)
            features[f"{category}_ratio"] = ratio
            weighted += self.category_weights.get(category, 1.0) * ratio
        score = math.tanh(self.bias_scale * weighted) if weighted > 0 else 0.0
        result = (features, max(0.0, min(1.0, score)))
        self._score_cache[cache_key] = result
        return result

    def signature(self):
        digest = hashlib.sha1()
        digest.update(str(self.bias_scale).encode("utf-8"))
        for category in CATEGORIES:
            digest.update(category.encode("utf-8"))
            digest.update(str(self.category_weights.get(category, 1.0)).encode("utf-8"))
            digest.update(str(len(self.lexicons[category])).encode("utf-8"))
            for token in sorted(self.lexicons[category]):
                digest.update(token.encode("utf-8"))
        return digest.hexdigest()[:12]


def apply_text_debias(embedding, bias_score, alpha_text, min_scale=0.05):
    scale = 1.0 - float(alpha_text) * float(bias_score)
    scale = max(float(min_scale), min(1.0, scale))
    return embedding * scale
