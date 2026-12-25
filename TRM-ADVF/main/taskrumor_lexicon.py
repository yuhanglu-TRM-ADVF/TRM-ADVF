# -*- coding: utf-8 -*-
# @File    : taskrumor_lexicon.py
# @Note    : Task-rumor lexicon guided node embedding enhancement for P2T3.
#
# This file does NOT train Word2Vec.
# It only loads an external task-rumor lexicon and uses the existing Word2Vec
# embedding matrix to enhance source/comment node text embeddings.

import hashlib
import os.path as osp
from typing import Dict, List, Tuple, Optional

import torch


class TaskRumorLexicon:
    """
    Load task-rumor lexicons and enhance node-level Word2Vec sentence embeddings.

    Expected lexicon directory:

        <lexicon-directory>/
            rumor_judgement.tsv
            propagation_style.tsv
            uncertainty.tsv
            evidence.tsv

    Each line format:
        word<TAB>weight

    Examples:
        谣言    1.0
        网传    1.0
        未经证实    1.0
        官方通报    1.0

    Weight is optional. If omitted, default weight = 1.0.
    """

    CATEGORY_FILES = {
        "rumor_judgement": "rumor_judgement.tsv",
        "propagation_style": "propagation_style.tsv",
        "uncertainty": "uncertainty.tsv",
        "evidence": "evidence.tsv",
    }

    def __init__(
        self,
        lexicon_dir: str,
        alpha: float = 0.3,
        source_scale: float = 0.5,
        comment_scale: float = 1.0,
        boost_norm_cap: float = 0.3,
        min_term_len_for_phrase_match: int = 2,
        strict: bool = True,
        verbose: bool = True,
    ):
        """
        Args:
            lexicon_dir:
                Path to lexicon directory.

            alpha:
                Global enhancement strength.

            source_scale:
                Enhancement scale for source node.

            comment_scale:
                Enhancement scale for deep/shallow comment nodes.

            boost_norm_cap:
                Maximum residual norm relative to base embedding norm.
                Example:
                    boost_norm_cap = 0.3 means:
                    ||residual|| <= 0.3 * ||base_embedding||

            min_term_len_for_phrase_match:
                Minimum character length for phrase substring matching.
                Single-character terms are not matched by substring to avoid noise.

            verbose:
                Whether to print lexicon loading information.
        """
        self.lexicon_dir = lexicon_dir
        self.alpha = float(alpha)
        self.source_scale = float(source_scale)
        self.comment_scale = float(comment_scale)
        self.boost_norm_cap = float(boost_norm_cap)
        self.min_term_len_for_phrase_match = int(min_term_len_for_phrase_match)
        self.strict = bool(strict)
        self.verbose = verbose

        self.category_terms: Dict[str, Dict[str, float]] = {}
        self.all_terms: Dict[str, float] = {}
        self.loaded_files: List[str] = []
        self.missing_files: List[str] = []
        self._signature = ""

        self._load_lexicons()

    def _load_lexicons(self) -> None:
        if not osp.isdir(self.lexicon_dir):
            raise FileNotFoundError(f"Lexicon directory not found: {self.lexicon_dir}")

        for category, filename in self.CATEGORY_FILES.items():
            path = osp.join(self.lexicon_dir, filename)
            terms = {}

            if not osp.exists(path):
                if self.verbose:
                    print(f"[TaskRumorLexicon] Warning: missing file {path}", flush=True)
                self.category_terms[category] = terms
                self.missing_files.append(path)
                continue

            self.loaded_files.append(path)
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue

                    parts = line.split()
                    if len(parts) == 0:
                        continue

                    term = parts[0].strip()
                    if not term:
                        continue
                    if term.lower() in {"term", "word"} and len(parts) >= 2 and parts[1].lower() in {"weight", "score"}:
                        continue

                    weight = 1.0
                    if len(parts) >= 2:
                        try:
                            weight = float(parts[1])
                        except ValueError:
                            weight = 1.0

                    # Clip unreasonable weights.
                    weight = max(0.0, min(float(weight), 1.0))

                    # Keep max weight if duplicate appears.
                    if term not in terms or weight > terms[term]:
                        terms[term] = weight

                    if term not in self.all_terms or weight > self.all_terms[term]:
                        self.all_terms[term] = weight

            self.category_terms[category] = terms

        self._signature = self._build_signature()
        if self.strict and len(self.all_terms) == 0:
            expected = ", ".join(self.CATEGORY_FILES.values())
            raise RuntimeError(
                "No task-rumor lexicon terms were loaded. "
                f"Expected files under {self.lexicon_dir}: {expected}"
            )

        if self.verbose:
            print(
                "[TaskRumorLexicon] Loaded lexicon from {}\n"
                "  rumor_judgement: {}\n"
                "  propagation_style: {}\n"
                "  uncertainty: {}\n"
                "  evidence: {}\n"
                "  unique total: {}\n"
                "  signature: {}".format(
                    self.lexicon_dir,
                    len(self.category_terms.get("rumor_judgement", {})),
                    len(self.category_terms.get("propagation_style", {})),
                    len(self.category_terms.get("uncertainty", {})),
                    len(self.category_terms.get("evidence", {})),
                    len(self.all_terms),
                    self._signature,
                ),
                flush=True,
            )

    def _build_signature(self) -> str:
        digest = hashlib.md5()
        digest.update(osp.abspath(self.lexicon_dir).encode("utf-8", errors="ignore"))
        for category, filename in sorted(self.CATEGORY_FILES.items()):
            path = osp.join(self.lexicon_dir, filename)
            digest.update(category.encode("utf-8"))
            digest.update(filename.encode("utf-8"))
            if not osp.exists(path):
                digest.update(b"<missing>")
                continue
            with open(path, "rb") as file_obj:
                for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()[:10]

    def signature(self) -> str:
        return self._signature

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """
        P2T3 uses 'word content' in most experiments, which is already space-tokenized.
        Therefore, we keep tokenization simple and consistent with the original code.
        """
        if text is None:
            return []
        return [tok for tok in str(text).split() if tok]

    @staticmethod
    def _compact(text: str) -> str:
        return "".join(str(text).split())

    @staticmethod
    def _has_word(word2vec, word: str) -> bool:
        return word in word2vec.word2idx and word != "<UNK>"

    @staticmethod
    def _get_word_vector(word2vec, word: str) -> Optional[torch.Tensor]:
        """
        Return a 1-D tensor [d_model] if word exists in current Word2Vec vocabulary.
        Unknown words are skipped instead of using <UNK>, because using <UNK> for
        lexicon enhancement would inject noise.
        """
        if not TaskRumorLexicon._has_word(word2vec, word):
            return None
        idx = word2vec.word2idx[word]
        return word2vec.embedding_matrix[idx]

    def _find_contiguous_span_tokens(self, term: str, tokens: List[str]) -> Optional[List[str]]:
        """
        For phrase lexicon terms without spaces, try to find a contiguous token span
        whose concatenation equals the term.

        Example:
            term = "官方通报"
            tokens = ["官方", "通报"]
            return ["官方", "通报"]

        This helps when the lexicon contains compact phrases while P2T3 text is
        space-tokenized.
        """
        if not term or not tokens:
            return None

        n = len(tokens)
        for i in range(n):
            joined = ""
            span = []
            for j in range(i, n):
                joined += tokens[j]
                span.append(tokens[j])

                if joined == term:
                    return span

                if len(joined) > len(term):
                    break

        return None

    def _term_vector(self, term: str, tokens: List[str], word2vec) -> Optional[torch.Tensor]:
        """
        Convert a lexicon term to a vector using the existing Word2Vec model.

        Priority:
            1. exact term in vocabulary;
            2. term contains spaces: sum known sub-token vectors;
            3. compact phrase matched by contiguous text tokens: sum span vectors;
            4. otherwise return None.
        """
        # 1. Exact vocabulary term.
        vec = self._get_word_vector(word2vec, term)
        if vec is not None:
            return vec

        # 2. Term written with spaces in lexicon.
        if " " in term:
            sub_vecs = []
            for tok in term.split():
                v = self._get_word_vector(word2vec, tok)
                if v is not None:
                    sub_vecs.append(v)
            if len(sub_vecs) > 0:
                return torch.stack(sub_vecs, dim=0).sum(dim=0)

        # 3. Compact phrase matched by contiguous tokens.
        span_tokens = self._find_contiguous_span_tokens(term, tokens)
        if span_tokens is not None:
            sub_vecs = []
            for tok in span_tokens:
                v = self._get_word_vector(word2vec, tok)
                if v is not None:
                    sub_vecs.append(v)
            if len(sub_vecs) > 0:
                return torch.stack(sub_vecs, dim=0).sum(dim=0)

        return None

    def _matched_terms(self, text: str) -> List[Tuple[str, float]]:
        """
        Match lexicon terms in node text.

        Matching strategy:
            - Exact token match for normal lexicon terms;
            - Phrase substring match for terms with length >= min_term_len_for_phrase_match;
            - Single-character terms are not substring-matched to avoid false positives.

        Returns:
            List of (term, weight). Each term appears at most once.
        """
        tokens = self._tokenize(text)
        token_set = set(tokens)
        compact_text = self._compact(text)

        matched = {}

        for term, weight in self.all_terms.items():
            if not term:
                continue

            hit = False

            # Exact token match.
            if term in token_set:
                hit = True

            # Lexicon term with spaces, e.g. "官方 通报".
            elif " " in term:
                padded_text = " " + " ".join(tokens) + " "
                padded_term = " " + " ".join(term.split()) + " "
                if padded_term in padded_text:
                    hit = True

            # Compact phrase match.
            elif len(term) >= self.min_term_len_for_phrase_match and term in compact_text:
                hit = True

            if hit:
                matched[term] = max(float(weight), matched.get(term, 0.0))

        return list(matched.items())

    def _role_scale(self, role: str) -> float:
        role = str(role).lower()
        if role == "source":
            return self.source_scale
        return self.comment_scale

    @torch.no_grad()
    def enhance_embedding(
        self,
        text: str,
        base_embedding: torch.Tensor,
        word2vec,
        role: str = "comment",
    ) -> torch.Tensor:
        """
        Enhance a P2T3 node embedding.

        Args:
            text:
                Original node text, usually post['source']['word content'] or
                comment['word content'].

            base_embedding:
                Original P2T3 sentence embedding with shape [1, d_model].
                It is produced by:
                    get_word2vec_embedding(self.word2vec, text)

            word2vec:
                Existing Main.word2vec.Embedding object.

            role:
                'source' or 'comment'. Deep/shallow comments can both use 'comment'.

        Returns:
            enhanced_embedding:
                Tensor with the same shape as base_embedding: [1, d_model].
        """
        if self.alpha <= 0:
            return base_embedding

        role_scale = self._role_scale(role)
        if role_scale <= 0:
            return base_embedding

        matched_terms = self._matched_terms(text)
        if len(matched_terms) == 0:
            return base_embedding

        tokens = self._tokenize(text)
        boost_vecs = []

        for term, weight in matched_terms:
            term_vec = self._term_vector(term, tokens, word2vec)
            if term_vec is None:
                continue
            boost_vecs.append(float(weight) * term_vec.to(base_embedding.device).type_as(base_embedding))

        if len(boost_vecs) == 0:
            return base_embedding

        boost = torch.stack(boost_vecs, dim=0).sum(dim=0).view_as(base_embedding)
        residual = self.alpha * role_scale * boost

        # Norm cap: prevent lexicon residual from overwhelming original text semantics.
        if self.boost_norm_cap is not None and self.boost_norm_cap > 0:
            base_norm = torch.norm(base_embedding)
            residual_norm = torch.norm(residual)

            if base_norm > 0 and residual_norm > self.boost_norm_cap * base_norm:
                residual = residual * (self.boost_norm_cap * base_norm / (residual_norm + 1e-12))

        return base_embedding + residual

    def count_matches(self, text: str) -> int:
        """
        Simple diagnostic function.
        """
        return len(self._matched_terms(text))

    def matched_terms(self, text: str) -> List[Tuple[str, float]]:
        """
        Public diagnostic function.
        """
        return self._matched_terms(text)
