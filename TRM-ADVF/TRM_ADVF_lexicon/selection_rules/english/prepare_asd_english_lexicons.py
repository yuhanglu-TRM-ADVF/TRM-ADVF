# -*- coding: utf-8 -*-
"""Build one fixed English ASD-mid lexicon for raw-text rumor experiments.

This follows the Chinese ``asd_lexicon_mid`` idea:

* anchor terms define the projection direction;
* score terms decide node-level debias strength;
* evidence-cap terms protect verification/evidence language from over-removal.

The Chinese ASD-mid file layout and capacity limits are retained, but English
lexical roles are defined independently. Only corpus-covered high-intensity
affect, sensationalism, urgency and engagement cues from the selected external
resources or explicit PHEME high-hit list may enter the projection direction.
Uncertainty, evidentiality, stance and task-label cues are retained as
gate/protection signals instead of being treated as removable shortcuts.

External affect lexicons are candidate pools, not shortcut lexicons. Target
corpus text is used only for unlabeled coverage/frequency ranking. It cannot
introduce arbitrary terms, and rumor/event/stance labels are never read.
"""
import argparse
import json
import os
import os.path as osp
import re
import unicodedata
from collections import Counter, OrderedDict, defaultdict


SCRIPT_DIR = osp.dirname(osp.abspath(__file__))
PROJECT_ROOT = osp.abspath(osp.join(SCRIPT_DIR, ".."))
# Input paths are supplied by the user.  No workstation-specific paths are
# embedded in this public selector.
DEFAULT_OUTPUT_DIR = None
DEFAULT_SELECTED_SOURCE_DIR = None
DEFAULT_GLOVE_PATH = None
DEFAULT_PHEME_CORPUS_DIRS = []

# Match the capacity limits of Data/lexicons/chinese/asd_lexicon_mid. These are
# upper bounds, not quotas: the English lexicon is never padded to reach them.
DEFAULT_ANCHOR_SIZE = 1200
DEFAULT_SHORTCUT_SCORE_SIZE = 10000
DEFAULT_UNCERTAINTY_SIZE = 1178
DEFAULT_EVIDENCE_SIZE = 334
DEFAULT_PROTECTION_CAP_SIZE = 200


PHEME_SHORTCUT_HIGH_HIT = """
breaking
urgent
alert
warning
viral
spreading
spread
shocking
panic
fear
scary
tragic
"""

MANUAL_UNCERTAINTY = """
unverified
not verified
unconfirmed
not confirmed
cannot confirm
can't confirm
unable to confirm
not sure
unsure
unclear
unknown
questionable
doubtful
allegedly
alleged
reportedly
supposedly
apparently
rumor?
rumour?
hoax?
fake?
real?
true?
false?
is this true
is it true
is this real
is it real
real or fake
true or false
can anyone confirm
anyone confirm
please confirm
need confirmation
needs confirmation
source?
proof?
evidence?
link?
any source
any proof
any evidence
any link
where is the source
what's the source
what is the source
source please
source pls
citation needed
i doubt
doubt it
sounds fake
seems fake
looks fake
smells fake
"""

PHEME_UNCERTAINTY_HIGH_HIT = """
unconfirmed
unverified
not confirmed
not verified
cannot confirm
can't confirm
unclear
unknown
not sure
unsure
alleged
allegedly
reportedly
supposedly
apparently
is this true
is it true
is this real
real or fake
true or false
anyone confirm
can anyone confirm
please confirm
source?
proof?
evidence?
link?
source please
citation needed
"""

MANUAL_EVIDENCE = """
official statement
official report
official confirmation
official source
official account
official update
police said
police say
police says
police statement
police report
police confirmed
authorities said
authorities confirmed
confirmed by
verified by
verified source
according to
reported by
reported in
cited by
cited in
fact check
fact-check
fact checked
fact-checked
fact checking
debunked
debunks
investigation
investigated
evidence
proof
source
sources
link
links
screenshot
screenshots
video
videos
photo
photos
footage
document
documents
statement
announcement
press release
press conference
report
reports
update
updates
reuters
associated press
ap news
bbc
cnn
guardian
nytimes
new york times
washington post
nbc
abc
cbs
sky news
who
cdc
nhs
fda
public health
health ministry
ministry of health
world health organization
"""

PHEME_EVIDENCE_HIGH_HIT = """
confirmed
confirms
official
official statement
official report
official source
police
police said
police confirmed
authorities
authorities said
authorities confirmed
statement
report
reports
source
sources
link
proof
evidence
video
photo
footage
screenshot
according to
reported by
reuters
associated press
ap news
bbc
guardian
cnn
"""

MANUAL_EVIDENCE_CAP = """
official statement
official report
official confirmation
police said
police statement
authorities said
authorities confirmed
confirmed by
verified by
according to
reported by
fact check
fact-check
fact checked
fact-checked
debunked
investigation
evidence
proof
source
sources
screenshot
screenshots
video
footage
document
documents
reuters
associated press
ap news
bbc
world health organization
who
cdc
nhs
fda
not sure
cannot confirm
can't confirm
unable to confirm
is this true
is it true
is this real
is it real
can anyone confirm
anyone confirm
please confirm
any source
any proof
any evidence
source please
citation needed
"""

PROTECT_TASK_CUE = """
fake
false
true
hoax
rumor
rumour
rumours
rumors
misinformation
disinformation
debunked
not true
false claim
fake news
fabricated
made up
lie
lies
liar
liars
lying
ridiculous
absurd
nonsense
bullshit
propaganda
biased
do not believe
support
deny
query
comment
stance
non-rumour
non-rumor
"""


STOP_TERMS = {
    "tweet", "tweets", "twitter", "retweeting", "facebook", "instagram",
    "people", "person", "thing", "things", "today", "yesterday", "tomorrow",
    "thread", "reply", "replies", "user", "users", "http", "https", "www",
    "covid", "covid19", "covid-19", "coronavirus", "virus", "pandemic",
}

TEXT_KEYS = {
    "content", "word content", "text", "full_text", "body", "message",
    "tweet", "reply", "comment", "raw_text", "clean_text", "sentence",
}


def normalize_term(term):
    """Normalize a candidate and remove URLs, controls, and stray symbols."""
    term = unicodedata.normalize("NFKC", str(term or "")).strip().lower().lstrip("\ufeff")
    term = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", term)
    term = term.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    term = re.sub(r"https?://\S+|www\.\S+", " ", term)
    term = re.sub(r"@\S+", " ", term)
    term = re.sub(r"#([a-z0-9_]+)", r"\1", term)
    term = re.sub(r"[^a-z0-9 '?-]+", " ", term, flags=re.UNICODE)
    # Keep a trailing question mark: in English rumor conversations,
    # "source?" and "fake?" are queries rather than source/fake assertions.
    term = re.sub(r"\s+", " ", term).strip(" -'")
    return term


def is_clean_english_term(term, max_words=4):
    term = normalize_term(term)
    if not term:
        return False
    if term in STOP_TERMS:
        return False
    if len(term) < 2 or len(term) > 48:
        return False
    if re.fullmatch(r"\d+", term):
        return False
    if ":" in term:
        return False
    words = term.split()
    if not 1 <= len(words) <= max_words:
        return False
    return all(re.search(r"[a-z]", word) for word in words)


def split_seed_terms(text):
    terms = []
    for line in str(text or "").splitlines():
        for item in re.split(r"[,\t;]+", line):
            item = normalize_term(item)
            if is_clean_english_term(item, max_words=5):
                terms.append(item)
    return terms


def dedupe_keep_order(items):
    seen = OrderedDict()
    for item in items:
        term = normalize_term(item)
        if term:
            seen.setdefault(term, None)
    return list(seen.keys())


def existing_paths(paths):
    return [path for path in paths if path and osp.exists(path)]


def dedupe_paths(paths):
    seen = OrderedDict()
    for path in paths:
        if not path:
            continue
        seen.setdefault(path, None)
    return list(seen.keys())


def resolve_project_path(path):
    if not path or osp.isabs(path):
        return path
    return osp.join(PROJECT_ROOT, path)


def load_glove_vocab(path, embedding_dim=200):
    path = resolve_project_path(path)
    if not path or not osp.isfile(path):
        raise FileNotFoundError(
            f"GloVe vocabulary file not found: {path}. The formal English ASD "
            "lexicon must verify that projection anchors have embedding vectors."
        )
    vocab = set()
    expected_columns = int(embedding_dim) + 1
    with open(path, "r", encoding="utf-8", errors="ignore") as file_obj:
        for line in file_obj:
            parts = line.rstrip().split()
            if len(parts) == expected_columns:
                vocab.add(parts[0].lower())
    if not vocab:
        raise ValueError(
            f"No {embedding_dim}d vectors were read from {path}; check --glove_path "
            "and --embedding_dim."
        )
    return vocab, path


def parse_term_line(line):
    line = str(line or "").strip().lstrip("\ufeff")
    if not line or line.startswith("#") or line.startswith("//"):
        return None, None
    # The released NRC per-emotion files may concatenate the header and the
    # first entry (for example, "Emotion-Intensity-Scoreoutraged"). Recover
    # that entry instead of parsing "English Word" as a candidate.
    nrc_header = "English Word\tEmotion-Intensity-Score"
    if line.startswith(nrc_header):
        line = line[len(nrc_header):].strip()
        if not line:
            return None, None
    if "#" in line:
        line = line.split("#", 1)[0].strip()
    parts = [part.strip() for part in re.split(r"[\t,;]+", line) if part.strip()]
    if not parts:
        return None, None
    token = normalize_term(parts[0])
    score = None
    for part in parts[1:]:
        try:
            score = float(part)
            break
        except ValueError:
            continue
    return token, score


def iter_term_files(paths):
    for path in paths:
        if not path:
            continue
        path = osp.abspath(path)
        if osp.isfile(path):
            yield path
        elif osp.isdir(path):
            for root, dirs, filenames in os.walk(path):
                dirs[:] = [d for d in dirs if d not in {".ipynb_checkpoints", "__pycache__", "__MACOSX"}]
                for filename in filenames:
                    if filename.startswith("._"):
                        continue
                    if filename.lower().endswith((".txt", ".tsv", ".csv", ".dic")):
                        yield osp.join(root, filename)


def external_source_name(path):
    filename = osp.basename(path).lower()
    if filename == "vader_lexicon.txt":
        return "external_vader"
    if "nrc-emotion-intensity" in filename:
        return "external_nrc_emotion_intensity"
    return "external_custom"


def read_external_terms(paths, max_words=4, vader_min_score=1.5, nrc_min_score=0.55):
    terms = []
    for path in iter_term_files(paths):
        source_name = external_source_name(path)
        with open(path, "r", encoding="utf-8", errors="ignore") as file_obj:
            for line in file_obj:
                token, score = parse_term_line(line)
                if not token or not is_clean_english_term(token, max_words=max_words):
                    continue
                if score is None:
                    continue
                if source_name == "external_vader" and abs(score) < vader_min_score:
                    continue
                if source_name == "external_nrc_emotion_intensity" and score < nrc_min_score:
                    continue
                terms.append((token, source_name, score, path))
    return terms


def _selected_external_sources(source_dir):
    vader = osp.join(source_dir, "vader", "vader_lexicon.txt")
    nrc_root = osp.join(source_dir, "nrc_emotion_intensity")
    nrc_files = [
        osp.join(nrc_root, f"{emotion}-NRC-Emotion-Intensity-Lexicon-v1.txt")
        for emotion in ("anger", "disgust", "fear", "sadness", "surprise")
    ]
    if not osp.exists(vader) and not any(osp.exists(path) for path in nrc_files):
        return None
    sources = {
        "anchor": [],
        "shortcut": [],
    }
    # Hu-Liu and other broad polarity lists are intentionally excluded here.
    # Polarity alone is not evidence that a word is a rumor shortcut.
    for path in [vader] + nrc_files:
        if osp.exists(path):
            sources["shortcut"].append(path)
    for path in [vader] + nrc_files:
        if osp.exists(path):
            sources["anchor"].append(path)
    return sources


def default_external_sources(source_dir=None):
    selected_sources = _selected_external_sources(source_dir or DEFAULT_SELECTED_SOURCE_DIR)
    if selected_sources is not None:
        return selected_sources

    sources = {
        "anchor": [],
        "shortcut": [],
    }
    vader = osp.join(
        PROJECT_ROOT,
        "lexicons", "vaderSentiment-master", "vaderSentiment-master",
        "vaderSentiment", "vader_lexicon.txt",
    )
    nrc_root = osp.join(
        PROJECT_ROOT,
        "lexicons", "NRC-Emotion-Intensity-Lexicon", "NRC-Emotion-Intensity-Lexicon",
        "OneFilePerEmotion",
    )
    nrc_files = [
        osp.join(nrc_root, f"{emotion}-NRC-Emotion-Intensity-Lexicon-v1.txt")
        for emotion in ("anger", "disgust", "fear", "sadness", "surprise")
    ]
    for path in [vader] + nrc_files:
        if osp.exists(path):
            sources["shortcut"].append(path)
    for path in [vader] + nrc_files:
        if osp.exists(path):
            sources["anchor"].append(path)
    return sources


def extract_texts_from_p2t3_post(post):
    texts = []
    source = post.get("source", {})
    if isinstance(source, dict):
        for key in ("content", "word content", "text", "full_text"):
            if isinstance(source.get(key), str):
                texts.append(source[key])
                break
    comment = post.get("comment", {})
    if isinstance(comment, dict):
        for chain in comment.get("deep conversation", []) or []:
            if not isinstance(chain, dict):
                continue
            for node in chain.get("comments", []) or []:
                if isinstance(node, dict):
                    for key in ("content", "word content", "text", "full_text"):
                        if isinstance(node.get(key), str):
                            texts.append(node[key])
                            break
        for node in comment.get("shallow conversation", []) or []:
            if isinstance(node, dict):
                for key in ("content", "word content", "text", "full_text"):
                    if isinstance(node.get(key), str):
                        texts.append(node[key])
                        break
    return texts


def extract_texts_recursive(obj, parent_key=""):
    texts = []
    if isinstance(obj, dict):
        texts.extend(extract_texts_from_p2t3_post(obj))
        for key, value in obj.items():
            if key in {"label", "veracity", "stance", "event", "split", "id", "id_str"}:
                continue
            if isinstance(value, str) and (key in TEXT_KEYS or len(value.split()) >= 4):
                texts.append(value)
            elif isinstance(value, (dict, list)):
                texts.extend(extract_texts_recursive(value, key))
    elif isinstance(obj, list):
        for item in obj:
            texts.extend(extract_texts_recursive(item, parent_key))
    elif isinstance(obj, str) and parent_key in TEXT_KEYS:
        texts.append(obj)
    return texts


def iter_json_files(paths, limit=0):
    count = 0
    for path in paths:
        if not path:
            continue
        path = osp.abspath(path)
        if osp.isfile(path) and path.lower().endswith(".json"):
            yield path
            count += 1
        elif osp.isdir(path):
            for root, dirs, filenames in os.walk(path):
                dirs[:] = [d for d in dirs if d not in {".ipynb_checkpoints", "__pycache__", "__MACOSX"}]
                for filename in filenames:
                    if filename.startswith("._") or not filename.lower().endswith(".json"):
                        continue
                    yield osp.join(root, filename)
                    count += 1
                    if limit > 0 and count >= limit:
                        return


def collect_doc_freq(corpus_dirs, tracked_terms, corpus_limit=0):
    tracked_terms = {normalize_term(term) for term in tracked_terms if normalize_term(term)}
    tracked_by_n = defaultdict(set)
    for term in tracked_terms:
        tracked_by_n[len(term.split())].add(term)
    doc_freq = Counter()
    for path in iter_json_files(corpus_dirs, limit=corpus_limit):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as file_obj:
                data = json.load(file_obj)
        except Exception:
            continue
        terms = set()
        for text in extract_texts_recursive(data):
            normalized = normalize_term(text)
            if not normalized:
                continue
            tokens = normalized.split()
            for token in set(tokens):
                if token in tracked_by_n[1]:
                    terms.add(token)
            for n in sorted(size for size in tracked_by_n if size > 1):
                for i in range(0, max(0, len(tokens) - n + 1)):
                    phrase = " ".join(tokens[i:i + n])
                    if phrase in tracked_by_n[n]:
                        terms.add(phrase)
        for term in terms:
            doc_freq[term] += 1
    return doc_freq


def add_terms(candidates, term_sources, terms, group, source_name, doc_freq=None, min_freq=0):
    for term in split_seed_terms(terms):
        if doc_freq is not None and min_freq > 0 and doc_freq.get(term, 0) < min_freq:
            continue
        candidates[term].add(group)
        term_sources[term].add(source_name)


def resolve_corpus_dirs(args):
    corpus_dirs = [resolve_project_path(path) for path in (args.corpus_dirs or [])]
    if args.use_default_pheme_corpus and not corpus_dirs:
        # Use one representation only. Converted and raw PHEME contain the
        # same threads and must not be double-counted during coverage ranking.
        defaults = existing_paths(DEFAULT_PHEME_CORPUS_DIRS)
        if defaults:
            corpus_dirs.append(defaults[0])
    return dedupe_paths(corpus_dirs)


def collect_candidates(args):
    external_source_dir = resolve_project_path(args.external_source_dir)
    default_sources = default_external_sources(external_source_dir)
    anchor_sources = [resolve_project_path(path) for path in (args.anchor_sources or [])]
    shortcut_sources = [resolve_project_path(path) for path in (args.shortcut_sources or [])]
    if not args.no_default_external:
        anchor_sources += default_sources["anchor"]
        shortcut_sources += default_sources["shortcut"]
    corpus_dirs = resolve_corpus_dirs(args)

    candidates = defaultdict(set)
    term_sources = defaultdict(set)
    term_source_files = defaultdict(set)
    term_external_strength = defaultdict(float)

    if not existing_paths(corpus_dirs):
        raise FileNotFoundError(
            "No corpus directory was found. Pass --corpus_dirs with converted raw-text "
            "PHEME data; corpus coverage is mandatory for formal lexicon generation."
        )

    external_paths = dedupe_paths(anchor_sources + shortcut_sources)
    if not external_paths and not args.allow_manual_only:
        raise ValueError(
            "No external lexicon was found. Prepare the permitted external "
            "lexical resources and pass their directory with "
            "--external_source_dir. "
            "Use --allow_manual_only only for an explicit smoke check."
        )
    if not args.no_default_external and not args.allow_manual_only:
        vader_count = sum(external_source_name(path) == "external_vader" for path in external_paths)
        nrc_count = sum(
            external_source_name(path) == "external_nrc_emotion_intensity"
            for path in external_paths
        )
        if vader_count != 1 or nrc_count != 5:
            raise ValueError(
                "The formal lexicon requires 1 VADER file and 5 NRC Emotion "
                f"Intensity files; found VADER={vader_count}, NRC={nrc_count}. "
                "Re-run collect_english_lexicon_sources.py and inspect its manifest."
            )

    add_terms(candidates, term_sources, MANUAL_UNCERTAINTY, "uncertainty", "curated_uncertainty")
    add_terms(candidates, term_sources, MANUAL_EVIDENCE, "evidence", "curated_evidence")
    for term in split_seed_terms(MANUAL_EVIDENCE_CAP):
        term_sources[term].add("curated_evidence_cap")
    for term in split_seed_terms(PROTECT_TASK_CUE):
        term_sources[term].add("fixed_task_cue_protection")

    external_records = read_external_terms(
        external_paths,
        max_words=3,
        vader_min_score=args.vader_min_score,
        nrc_min_score=args.nrc_min_score,
    )
    external_file_counts = Counter(osp.abspath(record[3]) for record in external_records)
    if not args.allow_manual_only:
        empty_external_files = [
            path for path in external_paths
            if external_file_counts.get(osp.abspath(path), 0) == 0
        ]
        if empty_external_files:
            raise ValueError(
                "External lexicon files were found but yielded no thresholded candidates: "
                + ", ".join(empty_external_files)
            )
    print(
        f"external lexicons parsed: files={len(external_file_counts)}, "
        f"thresholded_rows={len(external_records)}",
        flush=True,
    )
    for term, source_name, score, source_path in external_records:
        candidates[term].add("shortcut")
        term_sources[term].add(source_name)
        term_source_files[term].add(osp.abspath(source_path))
        if source_name == "external_vader":
            normalized_strength = min(1.0, abs(score) / 4.0)
        else:
            normalized_strength = min(1.0, abs(score))
        term_external_strength[term] = max(term_external_strength[term], normalized_strength)

    tracked_terms = set(candidates)
    for seed_text in (
        PHEME_SHORTCUT_HIGH_HIT,
        PHEME_UNCERTAINTY_HIGH_HIT,
        PHEME_EVIDENCE_HIGH_HIT,
        MANUAL_EVIDENCE_CAP,
        PROTECT_TASK_CUE,
    ):
        tracked_terms.update(split_seed_terms(seed_text))
    print("scanning corpus coverage:", *corpus_dirs, flush=True)
    doc_freq = collect_doc_freq(corpus_dirs, tracked_terms, corpus_limit=args.corpus_limit)
    print(f"corpus coverage complete: matched_terms={len(doc_freq)}", flush=True)
    add_terms(
        candidates, term_sources, PHEME_SHORTCUT_HIGH_HIT,
        "shortcut", "pheme_high_hit", doc_freq=doc_freq,
        min_freq=args.min_pheme_high_hit_freq,
    )
    add_terms(
        candidates, term_sources, PHEME_UNCERTAINTY_HIGH_HIT,
        "uncertainty", "pheme_high_hit", doc_freq=doc_freq,
        min_freq=args.min_pheme_high_hit_freq,
    )
    add_terms(
        candidates, term_sources, PHEME_EVIDENCE_HIGH_HIT,
        "evidence", "pheme_high_hit", doc_freq=doc_freq,
        min_freq=args.min_pheme_high_hit_freq,
    )
    return (
        candidates,
        term_sources,
        term_source_files,
        term_external_strength,
        doc_freq,
        anchor_sources,
        shortcut_sources,
        corpus_dirs,
        external_file_counts,
    )


def select_lexicons(args, candidates, term_sources, term_external_strength, doc_freq, embedding_vocab):
    protect = set(dedupe_keep_order(split_seed_terms(PROTECT_TASK_CUE)))
    active_protect = {term for term in protect if doc_freq.get(term, 0) >= args.min_score_freq}
    cap_seed = dedupe_keep_order(split_seed_terms(MANUAL_EVIDENCE_CAP))
    evidence_seed = set(dedupe_keep_order(split_seed_terms(MANUAL_EVIDENCE)))
    uncertainty_seed = set(dedupe_keep_order(split_seed_terms(MANUAL_UNCERTAINTY)))

    ranked = {"shortcut": [], "uncertainty": [], "evidence": []}
    for term, groups in candidates.items():
        if not is_clean_english_term(term, max_words=5):
            continue
        freq = doc_freq.get(term, 0)
        external_bonus = 1 if any(src.startswith("external") for src in term_sources[term]) else 0
        rank_key = (
            external_bonus,
            freq,
            term_external_strength.get(term, 0.0),
            len(term.split()),
            len(term),
        )
        for group in ranked:
            if group in groups:
                ranked[group].append((rank_key, term))

    for group in ranked:
        ranked[group].sort(reverse=True)

    blocked_anchor = protect | evidence_seed | uncertainty_seed | set(cap_seed)
    anchor_pool = []
    for _, term in ranked["shortcut"]:
        if term in blocked_anchor:
            continue
        if doc_freq.get(term, 0) >= args.min_anchor_freq and term in embedding_vocab:
            anchor_pool.append(term)

    shortcut_score = []
    for _, term in ranked["shortcut"]:
        if term in evidence_seed or term in uncertainty_seed or term in protect:
            continue
        if doc_freq.get(term, 0) >= args.min_anchor_freq:
            shortcut_score.append(term)
    uncertainty_score = [
        term for _, term in ranked["uncertainty"]
        if doc_freq.get(term, 0) >= args.min_score_freq
    ]
    evidence_score = [
        term for _, term in ranked["evidence"]
        if doc_freq.get(term, 0) >= args.min_score_freq
    ]

    # Protection terms share the existing ASD cap interface. This makes task
    # cues and strong evidence/verification phrases reduce removal strength
    # when they co-occur with a genuine shortcut cue.
    cap_terms = [term for term in cap_seed if doc_freq.get(term, 0) >= args.min_score_freq]
    cap_terms += sorted(active_protect)
    for _, term in ranked["evidence"]:
        if doc_freq.get(term, 0) < args.min_score_freq:
            continue
        if len(term.split()) >= 2 or term in {"reuters", "bbc", "cnn", "who", "cdc", "nhs", "fda"}:
            cap_terms.append(term)

    return {
        "anchor": dedupe_keep_order(anchor_pool)[:args.anchor_size],
        "shortcut_score": dedupe_keep_order(shortcut_score)[:args.score_size],
        "uncertainty_score": dedupe_keep_order(uncertainty_score)[:args.uncertainty_size],
        "evidence_score": dedupe_keep_order(evidence_score)[:args.evidence_size],
        "evidence_cap": dedupe_keep_order(cap_terms)[:args.evidence_cap_size],
        "protect_task_cue": sorted(active_protect),
    }


def write_terms(path, terms):
    os.makedirs(osp.dirname(path), exist_ok=True)
    clean_terms = dedupe_keep_order([term for term in terms if is_clean_english_term(term, max_words=5)])
    with open(path, "w", encoding="utf-8") as file_obj:
        for term in clean_terms:
            file_obj.write(term + "\n")
    return len(clean_terms)


def write_outputs(args, selected, metadata):
    counts = {
        "anchor": write_terms(osp.join(args.output_dir, "anchor", "shortcut_anchor.txt"), selected["anchor"]),
        "shortcut_score": write_terms(osp.join(args.output_dir, "score", "shortcut_score.txt"), selected["shortcut_score"]),
        "uncertainty_score": write_terms(osp.join(args.output_dir, "score", "uncertainty_score.txt"), selected["uncertainty_score"]),
        "evidence_score": write_terms(osp.join(args.output_dir, "score", "evidence_score.txt"), selected["evidence_score"]),
        "evidence_cap": write_terms(osp.join(args.output_dir, "cap", "evidence_cap.txt"), selected["evidence_cap"]),
        "protect_task_cue": write_terms(
            osp.join(args.output_dir, "protect", "task_cue_protect_only.txt"),
            selected["protect_task_cue"],
        ),
    }
    metadata["counts"] = counts
    os.makedirs(args.output_dir, exist_ok=True)
    with open(osp.join(args.output_dir, "metadata.json"), "w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, ensure_ascii=False, indent=2)
    with open(osp.join(args.output_dir, "README.md"), "w", encoding="utf-8") as file_obj:
        file_obj.write(
            "# English ASD Mid Lexicon\n\n"
            "One fixed English Anchor-Score Decoupled lexicon for PHEME/COVID/RumourEval.\n\n"
            "- `anchor/shortcut_anchor.txt`: corpus-covered high-intensity affect/urgency/engagement anchors.\n"
            "- `score/shortcut_score.txt`: shortcut scoring terms.\n"
            "- `score/uncertainty_score.txt`: uncertainty/query gate features; default removal weight is zero.\n"
            "- `score/evidence_score.txt`: evidentiality/source gate features; default removal weight is zero.\n"
            "- `cap/evidence_cap.txt`: evidence, verification and task-cue protection terms.\n"
            "- `protect/task_cue_protect_only.txt`: task-label cue terms excluded from anchors.\n\n"
            "Every selected term and its source are recorded in `term_provenance.json`.\n"
            "Formal generation fails unless one VADER and five NRC Emotion Intensity files are loaded.\n"
            "Corpus paths are used only for unlabeled coverage/frequency ranking; labels are not read.\n"
            "Capacity limits match Chinese asd_lexicon_mid and are not fill targets.\n"
        )
    return counts


def build_provenance(selected, term_sources, term_source_files, term_external_strength, doc_freq):
    provenance = {}
    source_counts = {}
    for group, terms in selected.items():
        provenance[group] = {
            term: {
                "sources": sorted(term_sources.get(term, set())),
                "source_files": sorted(term_source_files.get(term, set())),
                "external_strength": round(term_external_strength.get(term, 0.0), 6),
                "corpus_document_frequency": doc_freq.get(term, 0),
            }
            for term in terms
        }
        counts = Counter()
        for term in terms:
            sources = term_sources.get(term, set())
            if any(source.startswith("external_") for source in sources):
                counts["external_any"] += 1
            if any(source == "external_vader" for source in sources):
                counts["external_vader"] += 1
            if any(source == "external_nrc_emotion_intensity" for source in sources):
                counts["external_nrc_emotion_intensity"] += 1
            if any(source.startswith("curated_") for source in sources):
                counts["curated"] += 1
            if "pheme_high_hit" in sources:
                counts["pheme_high_hit"] += 1
            if "fixed_task_cue_protection" in sources:
                counts["fixed_task_cue_protection"] += 1
            if not sources:
                counts["fixed_protection_only"] += 1
        source_counts[group] = dict(sorted(counts.items()))
    return provenance, source_counts


def build_candidate_audit(candidates, term_sources, doc_freq, selected, embedding_vocab):
    audit = {}
    selected_anchor = set(selected["anchor"])
    selected_shortcut = set(selected["shortcut_score"])
    source_groups = {
        "external_vader": lambda sources: "external_vader" in sources,
        "external_nrc_emotion_intensity": lambda sources: "external_nrc_emotion_intensity" in sources,
        "curated": lambda sources: any(source.startswith("curated_") for source in sources),
        "pheme_high_hit": lambda sources: "pheme_high_hit" in sources,
    }
    for source_name, predicate in source_groups.items():
        terms = {term for term in candidates if predicate(term_sources.get(term, set()))}
        covered = {term for term in terms if doc_freq.get(term, 0) > 0}
        audit[source_name] = {
            "candidate_terms": len(terms),
            "corpus_covered_terms": len(covered),
            "glove_covered_terms": len(terms & embedding_vocab),
            "selected_anchor_terms": len(terms & selected_anchor),
            "selected_shortcut_score_terms": len(terms & selected_shortcut),
        }
    return audit


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--external_source_dir", type=str, required=True)
    parser.add_argument("--glove_path", type=str, required=True)
    parser.add_argument("--embedding_dim", type=int, default=200)
    parser.add_argument("--anchor_sources", nargs="*", default=[])
    parser.add_argument("--shortcut_sources", nargs="*", default=[])
    parser.add_argument("--corpus_dirs", nargs="+", required=True)
    parser.add_argument("--corpus_limit", type=int, default=0)
    parser.add_argument("--anchor_size", type=int, default=DEFAULT_ANCHOR_SIZE)
    parser.add_argument("--score_size", type=int, default=DEFAULT_SHORTCUT_SCORE_SIZE)
    parser.add_argument("--uncertainty_size", type=int, default=DEFAULT_UNCERTAINTY_SIZE)
    parser.add_argument("--evidence_size", type=int, default=DEFAULT_EVIDENCE_SIZE)
    parser.add_argument("--evidence_cap_size", type=int, default=DEFAULT_PROTECTION_CAP_SIZE)
    parser.add_argument("--min_anchor_freq", type=int, default=2)
    parser.add_argument("--min_anchor_terms", type=int, default=20)
    parser.add_argument("--min_external_anchor_terms", type=int, default=50)
    parser.add_argument("--min_score_freq", type=int, default=2)
    parser.add_argument("--min_pheme_high_hit_freq", type=int, default=2)
    parser.add_argument("--vader_min_score", type=float, default=1.5)
    parser.add_argument("--nrc_min_score", type=float, default=0.55)
    parser.add_argument("--use_default_pheme_corpus", action="store_true", default=True)
    parser.add_argument("--no_default_pheme_corpus", dest="use_default_pheme_corpus", action="store_false")
    parser.add_argument("--no_default_external", action="store_true")
    parser.add_argument(
        "--allow_manual_only",
        action="store_true",
        help="Allow a non-formal manual-only smoke-check lexicon.",
    )
    return parser.parse_args()


def validate_args(args):
    for name in (
        "anchor_size", "score_size", "uncertainty_size", "evidence_size",
        "evidence_cap_size", "min_anchor_freq", "min_anchor_terms",
        "min_external_anchor_terms", "min_score_freq", "min_pheme_high_hit_freq",
        "embedding_dim",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name} must be >= 1.")
    if args.anchor_size < args.min_anchor_terms:
        raise ValueError("--anchor_size must be >= --min_anchor_terms.")
    if args.anchor_size < args.min_external_anchor_terms and not args.allow_manual_only:
        raise ValueError("--anchor_size must be >= --min_external_anchor_terms.")
    if not 0.0 <= args.vader_min_score <= 4.0:
        raise ValueError("--vader_min_score must be in [0, 4].")
    if not 0.0 <= args.nrc_min_score <= 1.0:
        raise ValueError("--nrc_min_score must be in [0, 1].")


def main():
    args = parse_args()
    validate_args(args)
    args.output_dir = resolve_project_path(args.output_dir)
    args.external_source_dir = resolve_project_path(args.external_source_dir)
    (
        candidates,
        term_sources,
        term_source_files,
        term_external_strength,
        doc_freq,
        anchor_sources,
        shortcut_sources,
        corpus_dirs,
        external_file_counts,
    ) = collect_candidates(args)
    print("loading GloVe vocabulary:", resolve_project_path(args.glove_path), flush=True)
    embedding_vocab, resolved_glove_path = load_glove_vocab(args.glove_path, args.embedding_dim)
    print(f"GloVe vocabulary loaded: {len(embedding_vocab)}", flush=True)
    selected = select_lexicons(
        args,
        candidates,
        term_sources,
        term_external_strength,
        doc_freq,
        embedding_vocab,
    )
    provenance, source_counts = build_provenance(
        selected,
        term_sources,
        term_source_files,
        term_external_strength,
        doc_freq,
    )
    candidate_audit = build_candidate_audit(
        candidates,
        term_sources,
        doc_freq,
        selected,
        embedding_vocab,
    )
    if len(selected["anchor"]) < args.min_anchor_terms:
        raise ValueError(
            f"Only {len(selected['anchor'])} PHEME-covered anchors have GloVe vectors; "
            f"need at least {args.min_anchor_terms} to build the ASD projection subspace."
        )
    external_anchor_count = sum(
        any(source.startswith("external_") for source in term_sources.get(term, set()))
        for term in selected["anchor"]
    )
    if not args.allow_manual_only and external_anchor_count < args.min_external_anchor_terms:
        raise ValueError(
            f"Only {external_anchor_count} externally sourced anchors survived corpus/GloVe "
            f"filtering; need at least {args.min_external_anchor_terms}. Check corpus text extraction "
            "and external thresholds before formal use."
        )
    metadata = {
        "name": "asd_lexicon_mid_en",
        "schema_version": 2,
        "method": "English ASD-mid: corpus-covered affect/propagation shortcut projection plus uncertainty/evidence/task-cue protection",
        "corpus_dirs": corpus_dirs,
        "corpus_limit": args.corpus_limit,
        "external_source_dir": args.external_source_dir,
        "glove_path": resolved_glove_path,
        "embedding_dim": args.embedding_dim,
        "glove_vocab_size": len(embedding_vocab),
        "anchor_sources": anchor_sources,
        "shortcut_sources": shortcut_sources,
        "external_file_candidate_counts": dict(sorted(external_file_counts.items())),
        "anchor_size": args.anchor_size,
        "score_size": args.score_size,
        "uncertainty_size": args.uncertainty_size,
        "evidence_size": args.evidence_size,
        "evidence_cap_size": args.evidence_cap_size,
        "min_anchor_freq": args.min_anchor_freq,
        "min_anchor_terms": args.min_anchor_terms,
        "min_external_anchor_terms": args.min_external_anchor_terms,
        "min_score_freq": args.min_score_freq,
        "min_pheme_high_hit_freq": args.min_pheme_high_hit_freq,
        "vader_min_score": args.vader_min_score,
        "nrc_min_score": args.nrc_min_score,
        "selected_source_counts": source_counts,
        "candidate_source_audit": candidate_audit,
        "formal_external_sources_complete": (
            not args.allow_manual_only
            and sum(external_source_name(path) == "external_vader" for path in dedupe_paths(anchor_sources + shortcut_sources)) == 1
            and sum(
                external_source_name(path) == "external_nrc_emotion_intensity"
                for path in dedupe_paths(anchor_sources + shortcut_sources)
            ) == 5
        ),
        "top_corpus_terms": doc_freq.most_common(100),
        "notes": [
            "The script does not read rumor/veracity/stance labels.",
            "Chinese ASD-mid sizes are capacity limits only; English lists are not padded.",
            "Task cue terms are protected and excluded from projection anchors and shortcut scores.",
            "PHEME/COVID/RumourEval text is used for unlabeled coverage/frequency ranking only.",
            "Target-corpus frequency cannot introduce an otherwise unsupported candidate term.",
            "By default the script auto-detects local PHEME raw/converted text paths when available.",
            "English rumor-discourse candidates are retained only when their unlabeled document frequency reaches the configured threshold.",
            "Only high-intensity VADER/NRC candidates observed in PHEME enter shortcut lists.",
            "Shortcut candidates come only from VADER/NRC and the explicit PHEME high-hit list.",
            "Curated uncertainty/evidence terms are gate/protection features and must pass corpus coverage filtering.",
            "Uncertainty and evidence are gate/protection features; English training defaults their removal weights to zero.",
            "Event/topic words such as covid/coronavirus are not shortcut anchors.",
        ],
    }
    counts = write_outputs(args, selected, metadata)
    with open(osp.join(args.output_dir, "term_provenance.json"), "w", encoding="utf-8") as file_obj:
        json.dump(provenance, file_obj, ensure_ascii=False, indent=2)
    print("English ASD mid lexicons are written to:", args.output_dir)
    for key, value in counts.items():
        print(f"{key}\t{value}")
    print("selected source counts:")
    for group, counts_by_source in source_counts.items():
        print(group, json.dumps(counts_by_source, ensure_ascii=False, sort_keys=True))
    print("candidate source audit:")
    print(json.dumps(candidate_audit, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
