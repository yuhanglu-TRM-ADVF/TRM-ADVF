# -*- coding: utf-8 -*-
"""Build Anchor-Score Decoupled Chinese lexicons for projection debiasing.

The output is intentionally simple:

<output_dir>/
  anchor/shortcut_anchor.txt
  score/shortcut_score.txt
  score/uncertainty_score.txt
  score/evidence_score.txt
  cap/evidence_cap.txt

Anchor terms define the projection direction. Score/cap terms decide how much
that direction is used for each text node.
"""
import argparse
import json
import os
import os.path as osp
import re
import unicodedata
from collections import Counter, defaultdict


MANUAL_ANCHOR = """
谣言 传谣 造谣 辟谣 谣传 流言 传言 假消息 假新闻 虚假 虚假消息 虚假信息 不实
消息不实 信息不实 内容不实 假的 是假 是假的 假图 假视频 假截图 假通报
网传 网曝 网传消息 网传视频 网传图片 网传截图 网上疯传 朋友圈疯传 疯传
别信 不要信 勿信 别转 勿转 已辟谣 官方辟谣 警方辟谣 被辟谣 系谣言
纯属谣言 均为谣言 恶意造谣 散布谣言 查无实据 编造消息 捏造事实
求证 求辟谣 真假 真的假的 真假难辨 是否属实 属实吗 是真的吗 是不是真的
靠谱吗 可信么 可信吗 未经证实 尚未证实 暂未证实 待证实 未经核实 暂未核实
无法确认 无法证实 有待核实 有待证实 存疑
"""

MANUAL_EVIDENCE = """
官方通报 警方通报 官方回应 警方回应 官方发布 官方消息 官方声明 官方公告
权威发布 权威回应 权威通报 媒体报道 新闻报道 央视新闻 新华社 人民日报
检测报告 调查结果 核查结果 事实核查 公开资料 公开信息 公开报道
证据 截图 视频 原文 链接 通报 声明 公告 发布会 记者 采访 调查
已确认 已证实 经核实 经查证
"""

RUMOR_PATTERNS = (
    "谣", "辟谣", "造谣", "传谣", "假消息", "假新闻", "虚假", "不实", "假的", "网传", "网曝",
    "疯传", "流言", "传言", "别信", "勿信", "勿转", "查无实据", "捏造", "编造",
)
SENTIMENT_SOURCE_HINTS = (
    "positive",
    "negative",
    "boson",
    "ntusd",
    "tsinghua",
    "hownet",
    "emotion",
    "opinion",
    "sentiment",
    "subjective",
)
UNCERTAINTY_PATTERNS = (
    "求证", "真假", "真的假的", "属实", "真的吗", "是不是", "靠谱吗", "可信", "证实吗", "证据吗",
    "来源", "出处", "待证实", "未经证实", "未经核实", "无法确认", "无法证实", "存疑",
)
EVIDENCE_PATTERNS = (
    "官方", "通报", "回应", "发布", "声明", "公告", "警方", "权威", "媒体", "报道", "来源",
    "出处", "证据", "截图", "视频", "链接", "记者", "采访", "调查", "核实", "查证", "证实",
)
GENERIC_EVIDENCE_SINGLE = {"官方", "回应", "报道", "来源", "出处", "证据", "视频", "截图", "链接"}
STOP_TERMS = {
    "微博", "评论", "转发", "今天", "现在", "这个", "那个", "我们", "你们", "他们",
    "哈哈", "呵呵", "可以", "因为", "所以", "真的", "不是", "没有",
}


def str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def normalize_term(term):
    """Normalize a Chinese candidate and remove non-content symbols."""
    term = unicodedata.normalize("NFKC", str(term or "")).strip().lstrip("\ufeff")
    term = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", term)
    term = "".join(
        character
        for character in term
        if not unicodedata.category(character).startswith(("P", "S"))
    )
    term = re.sub(r"\s+", "", term)
    return term


def keep_term(term, min_len=2, max_len=18):
    term = normalize_term(term)
    if len(term) < min_len or len(term) > max_len:
        return False
    if term in STOP_TERMS:
        return False
    if re.fullmatch(r"[0-9A-Za-z_./:-]+", term):
        return False
    return True


def split_terms(text):
    return [normalize_term(item) for item in re.split(r"[\s,，、]+", text) if keep_term(item)]


def split_line(line):
    line = str(line or "").strip().lstrip("\ufeff")
    if not line or line.startswith("#") or line.startswith("//"):
        return None
    if "#" in line:
        line = line.split("#", 1)[0].strip()
    parts = re.split(r"[\t,，\s]+", line)
    if len(parts) >= 2:
        try:
            float(parts[-1])
            return normalize_term("".join(parts[:-1]))
        except ValueError:
            pass
    return normalize_term(parts[0]) if parts else None


def iter_files(paths):
    for path in paths:
        if not path:
            continue
        path = osp.abspath(path)
        if osp.isfile(path):
            yield path
        elif osp.isdir(path):
            for root, dirs, files in os.walk(path):
                dirs[:] = [item for item in dirs if item not in {".ipynb_checkpoints", "__pycache__"}]
                for filename in files:
                    if filename.lower().endswith((".txt", ".dic", ".csv", ".tsv")):
                        yield osp.join(root, filename)


def read_lines(path):
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            with open(path, "r", encoding=encoding, errors="strict") as file_obj:
                yield from file_obj
            return
        except UnicodeError:
            continue
        except OSError:
            return
    with open(path, "r", encoding="utf-8", errors="ignore") as file_obj:
        yield from file_obj


def classify_term(term, source_name=""):
    groups = set()
    source_lower = source_name.lower()
    if any(pattern in term for pattern in RUMOR_PATTERNS) or "rumor" in source_lower:
        groups.add("shortcut")
    if any(hint in source_lower for hint in SENTIMENT_SOURCE_HINTS):
        groups.add("shortcut")
    if any(pattern in term for pattern in UNCERTAINTY_PATTERNS) or "question" in source_lower:
        groups.add("uncertainty")
    if any(pattern in term for pattern in EVIDENCE_PATTERNS):
        groups.add("evidence")
    if "negation" in source_lower or "否定" in source_name or "否认" in source_name:
        groups.add("shortcut")
    return groups


def token_docs_from_train(train_raw_dir, content_key):
    doc_freq = Counter()
    if not train_raw_dir or not osp.isdir(train_raw_dir):
        return doc_freq
    for root, dirs, files in os.walk(train_raw_dir):
        dirs[:] = [item for item in dirs if item not in {".ipynb_checkpoints", "__pycache__"}]
        for filename in files:
            if not filename.endswith(".json"):
                continue
            path = osp.join(root, filename)
            try:
                import json
                post = json.load(open(path, "r", encoding="utf-8"))
            except Exception:
                continue
            texts = []
            source = post.get("source", {})
            for key in (content_key, "word content", "content"):
                if source.get(key):
                    texts.append(str(source[key]))
                    break
            for chain in post.get("comment", {}).get("deep conversation", []):
                for comment in chain.get("comments", []):
                    for key in (content_key, "word content", "content"):
                        if comment.get(key):
                            texts.append(str(comment[key]))
                            break
            for comment in post.get("comment", {}).get("shallow conversation", []):
                for key in (content_key, "word content", "content"):
                    if comment.get(key):
                        texts.append(str(comment[key]))
                        break
            terms = set()
            for text in texts:
                compact = str(text).replace(" ", "")
                for pattern in set(RUMOR_PATTERNS + UNCERTAINTY_PATTERNS + EVIDENCE_PATTERNS):
                    if len(pattern) >= 2 and pattern in compact:
                        terms.add(pattern)
                for token in str(text).split():
                    token = normalize_term(token)
                    if keep_term(token):
                        terms.add(token)
            for term in terms:
                doc_freq[term] += 1
    return doc_freq


def collect_candidates(source_dirs, train_raw_dir, content_key):
    candidates = defaultdict(set)
    term_sources = defaultdict(set)
    for term in split_terms(MANUAL_ANCHOR):
        candidates[term].update(classify_term(term))
        term_sources[term].add("manual_anchor")
    for term in split_terms(MANUAL_EVIDENCE):
        candidates[term].add("evidence")
        term_sources[term].add("manual_evidence")

    for path in iter_files(source_dirs):
        source_name = osp.basename(path)
        rel = path
        for line in read_lines(path):
            term = split_line(line)
            if not term or not keep_term(term):
                continue
            groups = classify_term(term, source_name=source_name)
            if groups:
                candidates[term].update(groups)
                term_sources[term].add(rel)

    doc_freq = token_docs_from_train(train_raw_dir, content_key)
    for term, freq in doc_freq.items():
        groups = classify_term(term, source_name="train")
        if groups:
            candidates[term].update(groups)
            term_sources[term].add("train")
    return candidates, term_sources, doc_freq


def select_lexicons(candidates, term_sources, doc_freq, anchor_size, score_size, min_anchor_freq, evidence_cap_size):
    shortcut_terms = []
    uncertainty_terms = []
    evidence_terms = []
    cap_terms = []

    for term, groups in candidates.items():
        freq = doc_freq.get(term, 0)
        source_bonus = 2 if any(src.startswith("manual") for src in term_sources[term]) else 0
        rank_key = (source_bonus, freq, len(term))
        if "shortcut" in groups:
            shortcut_terms.append((rank_key, term))
        if "uncertainty" in groups:
            uncertainty_terms.append((rank_key, term))
        if "evidence" in groups:
            evidence_terms.append((rank_key, term))
            if term in split_terms(MANUAL_EVIDENCE) or (len(term) >= 4 and term not in GENERIC_EVIDENCE_SINGLE):
                cap_terms.append((rank_key, term))

    shortcut_terms.sort(reverse=True)
    uncertainty_terms.sort(reverse=True)
    evidence_terms.sort(reverse=True)
    cap_terms.sort(reverse=True)

    anchor_pool = []
    for rank_key, term in shortcut_terms + uncertainty_terms:
        if term in GENERIC_EVIDENCE_SINGLE:
            continue
        if "evidence" in candidates[term] and "shortcut" not in candidates[term] and "uncertainty" not in candidates[term]:
            continue
        if rank_key[0] > 0 or doc_freq.get(term, 0) >= min_anchor_freq:
            anchor_pool.append(term)

    anchor = dedupe_keep_order(anchor_pool)[:anchor_size]
    shortcut_score = dedupe_keep_order([term for _, term in shortcut_terms])[:score_size]
    uncertainty_score = dedupe_keep_order([term for _, term in uncertainty_terms])[:score_size]
    evidence_score = dedupe_keep_order([term for _, term in evidence_terms])[:score_size]
    evidence_cap = dedupe_keep_order([term for _, term in cap_terms])[:evidence_cap_size]
    return {
        "anchor": anchor,
        "shortcut_score": shortcut_score,
        "uncertainty_score": uncertainty_score,
        "evidence_score": evidence_score,
        "evidence_cap": evidence_cap,
    }


def dedupe_keep_order(items):
    seen = set()
    output = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def write_terms(path, terms):
    os.makedirs(osp.dirname(path), exist_ok=True)
    terms = sorted({normalize_term(term) for term in terms if keep_term(term)})
    with open(path, "w", encoding="utf-8") as file_obj:
        for term in terms:
            file_obj.write(term + "\n")
    return len(terms)


def write_outputs(output_dir, selected, metadata):
    os.makedirs(output_dir, exist_ok=True)
    counts = {
        "anchor": write_terms(osp.join(output_dir, "anchor", "shortcut_anchor.txt"), selected["anchor"]),
        "shortcut_score": write_terms(osp.join(output_dir, "score", "shortcut_score.txt"), selected["shortcut_score"]),
        "uncertainty_score": write_terms(osp.join(output_dir, "score", "uncertainty_score.txt"), selected["uncertainty_score"]),
        "evidence_score": write_terms(osp.join(output_dir, "score", "evidence_score.txt"), selected["evidence_score"]),
        "evidence_cap": write_terms(osp.join(output_dir, "cap", "evidence_cap.txt"), selected["evidence_cap"]),
    }
    metadata["counts"] = counts
    with open(osp.join(output_dir, "metadata.json"), "w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, ensure_ascii=False, indent=2)
    with open(osp.join(output_dir, "README.md"), "w", encoding="utf-8") as file_obj:
        file_obj.write(
            "# ASD Lexicon\n\n"
            "Anchor-Score Decoupled Lexical Debiasing lexicon.\n\n"
            "- `anchor/shortcut_anchor.txt`: builds projection subspace.\n"
            "- `score/*.txt`: computes node bias score.\n"
            "- `cap/evidence_cap.txt`: caps maximum debias strength for evidence phrases.\n"
        )
    return counts


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source_dirs", type=str, required=True,
        help="Comma-separated directories containing the external lexical resources.",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory for the generated role files.",
    )
    parser.add_argument(
        "--train_raw_dir", type=str, required=True,
        help="Training-only raw-post directory used for document frequency.",
    )
    parser.add_argument("--content_key", type=str, default="word content")
    parser.add_argument("--anchor_size", type=int, default=800)
    parser.add_argument("--score_size", type=int, default=5000)
    parser.add_argument("--evidence_cap_size", type=int, default=1000)
    parser.add_argument("--min_anchor_freq", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    source_dirs = [item.strip() for item in args.source_dirs.split(",") if item.strip()]
    candidates, term_sources, doc_freq = collect_candidates(source_dirs, args.train_raw_dir, args.content_key)
    selected = select_lexicons(
        candidates,
        term_sources,
        doc_freq,
        anchor_size=args.anchor_size,
        score_size=args.score_size,
        evidence_cap_size=args.evidence_cap_size,
        min_anchor_freq=args.min_anchor_freq,
    )
    metadata = {
        "name": "Anchor-Score Decoupled Lexicon",
        "source_dirs": source_dirs,
        "train_raw_dir": args.train_raw_dir,
        "content_key": args.content_key,
        "anchor_size": args.anchor_size,
        "score_size": args.score_size,
        "evidence_cap_size": args.evidence_cap_size,
        "min_anchor_freq": args.min_anchor_freq,
        "method": "anchor builds projection direction; score/cap controls debias strength",
    }
    counts = write_outputs(args.output_dir, selected, metadata)
    print(f"ASD lexicons are written to: {args.output_dir}", flush=True)
    for key, value in counts.items():
        print(f"{key}\t{value}", flush=True)


if __name__ == "__main__":
    main()
