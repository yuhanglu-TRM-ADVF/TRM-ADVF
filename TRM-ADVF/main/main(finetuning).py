# -*- coding: utf-8 -*-
import argparse
import json
import os
import os.path as osp
import random
import re
import shutil
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
dirname = osp.dirname(osp.abspath(__file__))
project_root = osp.abspath(dirname)
sys.path.append(project_root)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from sort import sort_dataset
from utils import write_json, write_log
from word2vec import Embedding, collect_sentence, train_word2vec
from taskbias_projection_collator import AdaptiveProjectionCollator
from taskbias_projection_dataset import TaskBiasProjectionSequenceTreeDataset
from taskbias_projection_model import TaskBiasProjectionP2T3
from asd_projection_debias import (
    ASDProjectionDebiaser,
    ASDWeightedLexiconScorer,
    load_asd_lexicons,
)
from evidence_readout import EvidenceLexiconScorer
from source_supcon_loss import source_supervised_contrastive_loss


def str2bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="Weibo")
    parser.add_argument("--unsup_dataset", type=str, default="UWeibo")
    parser.add_argument("--data_root", type=str, default="")

    parser.add_argument("--embedding_method", type=str, default="word2vec")
    parser.add_argument("--word_embedding_size", type=int, default=200)
    parser.add_argument("--cn_word_tokenization", type=str2bool, default=True)
    parser.add_argument("--unsup_train_size", type=int, default=95260)

    parser.add_argument("--use_chain_identifier", type=str2bool, default=True)
    parser.add_argument("--use_depth_embedding", type=str2bool, default=True)
    parser.add_argument("--use_type_embedding", type=str2bool, default=True)
    parser.add_argument("--max_sequence_length", type=int, default=1000)

    parser.add_argument("--d_model", type=int, default=200)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--dim_feedforward", type=int, default=1024)
    parser.add_argument("--measure", type=str, default="JSD")
    parser.add_argument("--pooling", type=str, default="level1")

    parser.add_argument("--ft_runs", type=int, default=5)
    parser.add_argument("--ft_batch_size", type=int, default=32)
    parser.add_argument("--ft_acc_batch_size", type=int, default=32)
    parser.add_argument("--ft_num_epochs", type=int, default=100)
    parser.add_argument("--ft_lr", type=float, default=5e-5)
    parser.add_argument("--ft_weight_decay", type=float, default=1e-3)
    parser.add_argument("--ft_warmup_ratio", type=float, default=0.1)
    parser.add_argument("--split", type=str, default="802")

    parser.add_argument(
        "--asd_lexicon_dir",
        type=str,
        default="",
    )
    parser.add_argument("--lexicon_alpha", type=float, default=0.1)
    parser.add_argument("--lexicon_bias_scale", type=float, default=3.0)
    parser.add_argument("--asd_shortcut_weight", type=float, default=1.0)
    parser.add_argument("--asd_uncertainty_weight", type=float, default=0.8)
    parser.add_argument("--asd_evidence_weight", type=float, default=0.3)
    parser.add_argument("--asd_evidence_cap", type=float, default=0.45)
    parser.add_argument("--projection_top_k", type=int, default=2)
    parser.add_argument("--projection_min_terms", type=int, default=20)
    parser.add_argument("--gate_hidden_dim", type=int, default=32)
    parser.add_argument("--gate_dropout", type=float, default=0.1)
    parser.add_argument("--gate_init_bias", type=float, default=-1.0)
    parser.add_argument("--gate_l1", type=float, default=0.0)
    parser.add_argument("--rdrop_alpha", type=float, default=0.0)
    parser.add_argument("--rdrop_start_epoch", type=int, default=1)
    parser.add_argument("--use_supcon", type=str2bool, default=False)
    parser.add_argument("--supcon_lambda", type=float, default=0.0)
    parser.add_argument("--supcon_temperature", type=float, default=0.1)
    parser.add_argument("--supcon_start_epoch", type=int, default=5)
    parser.add_argument("--contrastive_dim", type=int, default=128)
    parser.add_argument("--use_evidence_readout", type=str2bool, default=False)
    parser.add_argument(
        "--evidence_lexicon_dir",
        type=str,
        default="",
    )
    parser.add_argument("--evidence_weight", type=float, default=1.0)
    parser.add_argument("--uncertainty_readout_weight", type=float, default=0.7)
    parser.add_argument("--rumor_readout_weight", type=float, default=0.5)
    parser.add_argument("--evidence_temperature", type=float, default=1.0)
    parser.add_argument("--evidence_gamma_max", type=float, default=0.1)
    parser.add_argument("--evidence_gamma_init", type=float, default=-5.0)
    parser.add_argument("--evidence_dropout", type=float, default=0.1)
    parser.add_argument("--lexicon_encoding", type=str, default="utf-8")
    parser.add_argument("--lexicon_min_token_len", type=int, default=1)
    parser.add_argument("--debias_apply_to", type=str, choices=["comment", "source", "all"], default="comment")
    parser.add_argument(
        "--asd_match_mode",
        type=str,
        choices=["priority_longest", "legacy_token", "phrase_overlap", "legacy_phrase"],
        default="priority_longest",
    )
    parser.add_argument("--log_tag", type=str, default="")
    parser.add_argument("--seed", type=int, default=-1, help="Set >=0 for reproducible runs. Run r uses seed + r.")
    parser.add_argument("--deterministic", type=str2bool, default=False)
    parser.add_argument("--save_best_model", type=str2bool, default=False)
    parser.add_argument(
        "--best_model_metric",
        type=str,
        choices=["test_acc", "val_acc"],
        default="test_acc",
        help=(
            "Metric used only when --save_best_model True. "
            "Use test_acc for posthoc diagnosis on split=802; do not report it as validation model selection."
        ),
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=osp.join("Model", "posthoc_diagnosis"),
        help="Directory for optional diagnostic checkpoints. Only used when --save_best_model True.",
    )

    parser.add_argument("--cuda", type=str2bool, default=True)
    parser.add_argument("--gpu", type=int, default=0)

    return parser.parse_args()


def resolve_project_path(path):
    if not path:
        return path
    if osp.isabs(path):
        return path
    return osp.join(project_root, path)


def make_log_name(prefix, tag):
    timestamp = time.strftime("%Y-%m-%d %H-%M-%S", time.localtime(time.time()))
    tag = str(tag or "").strip()
    if tag:
        tag = re.sub(r'[\\/:*?"<>|]+', "_", tag)
        return f"{prefix}{tag}_{timestamp}"
    return f"{prefix}{timestamp}"


def set_run_seed(seed, deterministic=False):
    if seed is None or int(seed) < 0:
        return None
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    return seed


def validate_args(args):
    if args.embedding_method != "word2vec":
        raise ValueError("ASD+SupCon finetuning currently supports --embedding_method word2vec only.")
    if args.d_model != args.word_embedding_size:
        raise ValueError(
            "--d_model must equal --word_embedding_size because Word2Vec node vectors are added to "
            "chain/depth/type embeddings directly."
        )
    if args.d_model % args.num_heads != 0:
        raise ValueError("--d_model must be divisible by --num_heads for TransformerEncoderLayer.")
    if not 0.0 <= args.lexicon_alpha <= 1.0:
        raise ValueError("--lexicon_alpha should be in [0, 1].")
    if not 0.0 <= args.asd_evidence_cap <= 1.0:
        raise ValueError("--asd_evidence_cap should be in [0, 1].")
    if args.projection_top_k < 1:
        raise ValueError("--projection_top_k must be >= 1.")
    if args.projection_min_terms < 1:
        raise ValueError("--projection_min_terms must be >= 1.")
    if args.gate_hidden_dim < 1:
        raise ValueError("--gate_hidden_dim must be >= 1.")
    if not 0.0 <= args.gate_dropout < 1.0:
        raise ValueError("--gate_dropout should be in [0, 1).")
    if args.gate_l1 < 0.0:
        raise ValueError("--gate_l1 should be >= 0.")
    if args.rdrop_alpha < 0.0:
        raise ValueError("--rdrop_alpha should be >= 0.")
    if args.rdrop_start_epoch < 1:
        raise ValueError("--rdrop_start_epoch should be >= 1.")
    if args.supcon_lambda < 0.0:
        raise ValueError("--supcon_lambda should be >= 0.")
    if args.supcon_lambda > 0.0 and not args.use_supcon:
        raise ValueError("--supcon_lambda > 0 requires --use_supcon True.")
    if args.supcon_temperature <= 0.0:
        raise ValueError("--supcon_temperature should be > 0.")
    if args.supcon_start_epoch < 1:
        raise ValueError("--supcon_start_epoch should be >= 1.")
    if args.contrastive_dim < 1:
        raise ValueError("--contrastive_dim must be >= 1.")
    if args.evidence_temperature <= 0.0:
        raise ValueError("--evidence_temperature should be > 0.")
    if not 0.0 <= args.evidence_gamma_max <= 1.0:
        raise ValueError("--evidence_gamma_max should be in [0, 1].")
    if not 0.0 <= args.evidence_dropout < 1.0:
        raise ValueError("--evidence_dropout should be in [0, 1).")
    if args.ft_acc_batch_size < args.ft_batch_size:
        raise ValueError("--ft_acc_batch_size should be >= --ft_batch_size.")
    if args.ft_acc_batch_size % args.ft_batch_size != 0:
        raise ValueError("--ft_acc_batch_size should be divisible by --ft_batch_size.")


def create_log_dict(args, projection_signature, evidence_signature=None):
    modules = ["Anchor-Score Decoupled Projection Debias"]
    if args.use_evidence_readout:
        modules.append("Evidence-Guided Comment Readout")
    if args.use_supcon:
        modules.append("Source SupCon")
    return {
        "record": [],
        "model": "P2T3 + " + " + ".join(modules),
        "dataset": args.dataset,
        "unsup dataset": args.unsup_dataset,
        "data root": args.data_root,
        "embedding method": args.embedding_method,
        "word embedding size": args.word_embedding_size,
        "cn word tokenization": args.cn_word_tokenization,
        "unsup train size": args.unsup_train_size,
        "use chain identifier": args.use_chain_identifier,
        "use depth embedding": args.use_depth_embedding,
        "use type embedding": args.use_type_embedding,
        "max sequence length": args.max_sequence_length,
        "d model": args.d_model,
        "num layers": args.num_layers,
        "num heads": args.num_heads,
        "dim feedforward": args.dim_feedforward,
        "measure": args.measure,
        "pooling": args.pooling,
        "ft runs": args.ft_runs,
        "ft batch size": args.ft_batch_size,
        "ft acc batch size": args.ft_acc_batch_size,
        "ft num epochs": args.ft_num_epochs,
        "ft lr": args.ft_lr,
        "ft weight decay": args.ft_weight_decay,
        "ft warmup ratio": args.ft_warmup_ratio,
        "split": args.split,
        "asd lexicon dir": args.asd_lexicon_dir,
        "lexicon alpha": args.lexicon_alpha,
        "lexicon bias scale": args.lexicon_bias_scale,
        "asd shortcut weight": args.asd_shortcut_weight,
        "asd uncertainty weight": args.asd_uncertainty_weight,
        "asd evidence weight": args.asd_evidence_weight,
        "asd evidence cap": args.asd_evidence_cap,
        "projection top k": args.projection_top_k,
        "projection min terms": args.projection_min_terms,
        "gate input": "asd_score, shortcut_score, uncertainty_score, evidence_score, cap_hit, projection_ratio, text_len",
        "gate hidden dim": args.gate_hidden_dim,
        "gate dropout": args.gate_dropout,
        "gate init bias": args.gate_init_bias,
        "gate l1": args.gate_l1,
        "rdrop alpha": args.rdrop_alpha,
        "rdrop start epoch": args.rdrop_start_epoch,
        "use supcon": args.use_supcon,
        "supcon lambda": args.supcon_lambda,
        "supcon temperature": args.supcon_temperature,
        "supcon start epoch": args.supcon_start_epoch,
        "contrastive dim": args.contrastive_dim,
        "use evidence readout": args.use_evidence_readout,
        "evidence lexicon dir": args.evidence_lexicon_dir,
        "evidence readout signature": evidence_signature,
        "evidence weight": args.evidence_weight,
        "uncertainty readout weight": args.uncertainty_readout_weight,
        "rumor readout weight": args.rumor_readout_weight,
        "evidence temperature": args.evidence_temperature,
        "evidence gamma max": args.evidence_gamma_max,
        "evidence gamma init": args.evidence_gamma_init,
        "evidence dropout": args.evidence_dropout,
        "debias apply to": args.debias_apply_to,
        "asd match mode": args.asd_match_mode,
        "Log tag": args.log_tag,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "save best model": args.save_best_model,
        "best model metric": args.best_model_metric,
        "checkpoint dir": args.checkpoint_dir,
        "projection signature": projection_signature,
        "cuda": args.cuda,
        "gpu": args.gpu,
    }


def build_asd_debiaser(args, word2vec):
    asd_lexicon_dir = resolve_project_path(args.asd_lexicon_dir)
    if not osp.exists(asd_lexicon_dir):
        raise FileNotFoundError(f"ASD lexicon directory not found: {asd_lexicon_dir}")
    anchor_lexicons, score_lexicons, cap_lexicons = load_asd_lexicons(
        asd_lexicon_dir,
        encoding=args.lexicon_encoding,
        min_token_len=args.lexicon_min_token_len,
    )
    score_scorer = ASDWeightedLexiconScorer(
        score_lexicons=score_lexicons,
        cap_lexicons=cap_lexicons,
        score_weights={
            "shortcut": args.asd_shortcut_weight,
            "uncertainty": args.asd_uncertainty_weight,
            "evidence": args.asd_evidence_weight,
        },
        bias_scale=args.lexicon_bias_scale,
        evidence_cap=args.asd_evidence_cap,
        match_mode=args.asd_match_mode,
    )
    if not anchor_lexicons.get("shortcut_anchor"):
        raise ValueError("No ASD anchor terms loaded. Prepare the ASD lexicons first.")
    if score_scorer.is_empty():
        raise ValueError("No ASD score terms loaded. Prepare the ASD lexicons first.")
    return ASDProjectionDebiaser(
        word2vec=word2vec,
        anchor_lexicons=anchor_lexicons,
        score_scorer=score_scorer,
        top_k=args.projection_top_k,
        min_terms=args.projection_min_terms,
    )


def build_evidence_scorer(args):
    if not args.use_evidence_readout:
        return None
    evidence_lexicon_dir = resolve_project_path(args.evidence_lexicon_dir)
    if not osp.exists(evidence_lexicon_dir):
        raise FileNotFoundError(f"Evidence readout lexicon directory not found: {evidence_lexicon_dir}")
    return EvidenceLexiconScorer(
        evidence_lexicon_dir,
        encoding=args.lexicon_encoding,
        min_term_len=args.lexicon_min_token_len,
    )


def collect_sentences_from_root(data_root, datasets, unsup_train_size, content_key):
    sup_datasets = datasets[:-1]
    unsup_dataset = datasets[-1]
    sentences = []

    for dataset in sup_datasets:
        source_path = osp.join(data_root, dataset, "source")
        for filename in os.listdir(source_path):
            if filename.endswith(".json"):
                sentences += collect_sentence(osp.join(source_path, filename), content_key)

    unlabel_path = osp.join(data_root, unsup_dataset, "dataset", "raw")
    for i, filename in enumerate(os.listdir(unlabel_path)):
        if i == unsup_train_size:
            break
        if filename.endswith(".json"):
            sentences += collect_sentence(osp.join(unlabel_path, filename), content_key)
    return [sentence.split() for sentence in sentences]


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step) /
            float(max(1, num_training_steps - num_warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)


def symmetric_kl_loss(log_probs_a, log_probs_b):
    probs_a = log_probs_a.exp()
    probs_b = log_probs_b.exp()
    kl_ab = F.kl_div(log_probs_a, probs_b, reduction="batchmean")
    kl_ba = F.kl_div(log_probs_b, probs_a, reduction="batchmean")
    return 0.5 * (kl_ab + kl_ba)


def test(model, dataloader, num_classes):
    model.eval()
    error = 0.0
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in dataloader:
            if getattr(model, "use_evidence_readout", False):
                padded_sequences, bias_projections, gate_features, evidence_features, attention_mask, indexes, y = batch
                pred = model(
                    padded_sequences,
                    bias_projections,
                    gate_features,
                    attention_mask,
                    indexes,
                    evidence_features=evidence_features,
                )
            else:
                padded_sequences, bias_projections, gate_features, attention_mask, indexes, y = batch
                pred = model(padded_sequences, bias_projections, gate_features, attention_mask, indexes)
            error += F.nll_loss(pred, y.long().view(-1)).item() * padded_sequences.size(0)
            y_true += y.tolist()
            y_pred += pred.max(1).indices.tolist()

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = round(accuracy_score(y_true, y_pred), 4)
    precs, recs, f1s = [], [], []
    for label in range(num_classes):
        precs.append(round(precision_score(y_true == label, y_pred == label, zero_division=0), 4))
        recs.append(round(recall_score(y_true == label, y_pred == label, zero_division=0), 4))
        f1s.append(round(f1_score(y_true == label, y_pred == label, zero_division=0), 4))

    micro_p = round(precision_score(y_true, y_pred, labels=range(num_classes), average="micro", zero_division=0), 4)
    micro_r = round(recall_score(y_true, y_pred, labels=range(num_classes), average="micro", zero_division=0), 4)
    micro_f1 = round(f1_score(y_true, y_pred, labels=range(num_classes), average="micro", zero_division=0), 4)
    macro_p = round(precision_score(y_true, y_pred, labels=range(num_classes), average="macro", zero_division=0), 4)
    macro_r = round(recall_score(y_true, y_pred, labels=range(num_classes), average="macro", zero_division=0), 4)
    macro_f1 = round(f1_score(y_true, y_pred, labels=range(num_classes), average="macro", zero_division=0), 4)
    return error / len(dataloader.dataset), acc, precs, recs, f1s, [micro_p, micro_r, micro_f1], [macro_p, macro_r, macro_f1]


def test_and_log(model, val_loader, test_loader, num_classes, epoch, lr, loss, train_acc, ft_log_record):
    val_error, val_acc, _, _, _, _, _ = test(model, val_loader, num_classes)
    test_error, test_acc, test_precs, test_recs, test_f1s, test_micro_metric, test_macro_metric = \
        test(model, test_loader, num_classes)
    log_info = (
        "Epoch: {:03d}, LR: {:7f}, Loss: {:.7f}, Val ERROR: {:.7f}, Test ERROR: {:.7f}\n"
        "  Train ACC: {:.4f}, Validation ACC: {:.4f}, Test ACC: {:.4f}\n"
    ).format(epoch, lr, loss, val_error, test_error, train_acc, val_acc, test_acc)
    log_info += f"  Test PREC: {test_precs}, Test REC: {test_recs}, Test F1: {test_f1s}\n"
    log_info += f"  Test Micro Metric(PREC, REC, F1):{test_micro_metric}, Test Macro Metric(PREC, REC, F1):{test_macro_metric}"

    ft_log_record["val accs"].append(val_acc)
    ft_log_record["test accs"].append(test_acc)
    ft_log_record["test precs"].append(test_precs)
    ft_log_record["test recs"].append(test_recs)
    ft_log_record["test f1s"].append(test_f1s)
    ft_log_record["test micro metric"].append(test_micro_metric)
    ft_log_record["test macro metric"].append(test_macro_metric)
    return val_error, log_info, ft_log_record


def should_update_best(metric_value, val_error, best_metric_value, best_val_error):
    if best_metric_value is None:
        return True
    if metric_value > best_metric_value:
        return True
    if metric_value == best_metric_value and val_error < best_val_error:
        return True
    return False


def snapshot_processed_dir(source_dir, target_dir):
    if not source_dir or not osp.isdir(source_dir):
        return None
    if osp.exists(target_dir):
        shutil.rmtree(target_dir)
    shutil.copytree(source_dir, target_dir)
    return target_dir


def save_best_checkpoint(model, args, checkpoint_dir, k, r, epoch, run_seed, metric_value, val_acc, val_error,
                         test_acc, projection_signature, evidence_signature, test_processed_path=None):
    os.makedirs(checkpoint_dir, exist_ok=True)
    prefix = f"{args.dataset}_k{k}_run{r}_seed{run_seed if run_seed is not None else 'none'}"
    checkpoint_path = osp.join(checkpoint_dir, f"{prefix}_best.pt")
    metadata_path = osp.join(checkpoint_dir, f"{prefix}_best_meta.json")
    test_processed_snapshot = snapshot_processed_dir(
        test_processed_path,
        osp.join(checkpoint_dir, f"{prefix}_test_processed"),
    )
    torch.save(model.state_dict(), checkpoint_path)
    metadata = {
        "checkpoint_path": checkpoint_path,
        "epoch": int(epoch),
        "k": int(k),
        "run": int(r),
        "seed": run_seed,
        "dataset": args.dataset,
        "unsup_dataset": args.unsup_dataset,
        "data_root": args.data_root,
        "split": args.split,
        "embedding_method": args.embedding_method,
        "cn_word_tokenization": args.cn_word_tokenization,
        "unsup_train_size": args.unsup_train_size,
        "word_embedding_size": args.word_embedding_size,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "dim_feedforward": args.dim_feedforward,
        "measure": args.measure,
        "pooling": args.pooling,
        "use_chain_identifier": args.use_chain_identifier,
        "use_depth_embedding": args.use_depth_embedding,
        "use_type_embedding": args.use_type_embedding,
        "max_sequence_length": args.max_sequence_length,
        "asd_lexicon_dir": args.asd_lexicon_dir,
        "lexicon_alpha": args.lexicon_alpha,
        "lexicon_bias_scale": args.lexicon_bias_scale,
        "asd_shortcut_weight": args.asd_shortcut_weight,
        "asd_uncertainty_weight": args.asd_uncertainty_weight,
        "asd_evidence_weight": args.asd_evidence_weight,
        "asd_evidence_cap": args.asd_evidence_cap,
        "projection_top_k": args.projection_top_k,
        "projection_min_terms": args.projection_min_terms,
        "gate_hidden_dim": args.gate_hidden_dim,
        "gate_dropout": args.gate_dropout,
        "gate_init_bias": args.gate_init_bias,
        "debias_apply_to": args.debias_apply_to,
        "asd_match_mode": args.asd_match_mode,
        "rdrop_alpha": args.rdrop_alpha,
        "rdrop_start_epoch": args.rdrop_start_epoch,
        "use_supcon": args.use_supcon,
        "supcon_lambda": args.supcon_lambda,
        "supcon_temperature": args.supcon_temperature,
        "supcon_start_epoch": args.supcon_start_epoch,
        "use_evidence_readout": args.use_evidence_readout,
        "evidence_lexicon_dir": args.evidence_lexicon_dir,
        "best_model_metric": args.best_model_metric,
        "best_metric_value": float(metric_value),
        "val_acc": float(val_acc),
        "val_error": float(val_error),
        "test_acc": float(test_acc),
        "selection_rule": f"higher {args.best_model_metric}; tie-break lower val_error; diagnostic checkpoint only",
        "projection_signature": projection_signature,
        "evidence_signature": evidence_signature,
        "test_processed_path": test_processed_path,
        "test_processed_snapshot": test_processed_snapshot,
        "test_processed_snapshot_rel": (
            osp.relpath(test_processed_snapshot, project_root) if test_processed_snapshot else None
        ),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return checkpoint_path, metadata_path


if __name__ == "__main__":
    args = parse_args()
    validate_args(args)

    cn_datasets = ["DRWeibo", "Weibo", "UWeibo"]
    en_datasets = ["PHEME9", "Twitter", "UTwitter"]
    num_classes = 4 if "Twitter" in args.dataset or args.dataset == "PHEME" else 2

    lang, tokenize_mode, content_key, word2vec_datasets = "en", "word", "content", en_datasets
    if args.unsup_dataset == "UWeibo":
        lang = "cn"
        word2vec_datasets = cn_datasets
        if args.cn_word_tokenization:
            content_key = "word content"
        else:
            tokenize_mode = "char"

    data_root = resolve_project_path(args.data_root)
    os.makedirs(osp.join(project_root, "Log"), exist_ok=True)
    os.makedirs(osp.join(project_root, "Model"), exist_ok=True)
    word2vec_model_path = osp.join(
        project_root,
        "Model",
        f"w2v_{lang}_{tokenize_mode}_{args.unsup_train_size}_{args.word_embedding_size}.model",
    )

    if not osp.exists(word2vec_model_path) and args.embedding_method == "word2vec":
        sentences = collect_sentences_from_root(data_root, word2vec_datasets, args.unsup_train_size, content_key)
        w2v_model = train_word2vec(sentences, args.word_embedding_size)
        w2v_model.save(word2vec_model_path)

    word2vec = Embedding(word2vec_model_path) if args.embedding_method == "word2vec" else None
    bert_model = None
    adaptive_debiaser = build_asd_debiaser(args, word2vec)
    evidence_scorer = build_evidence_scorer(args)
    projection_signature = adaptive_debiaser.signature()
    evidence_signature = evidence_scorer.signature() if evidence_scorer is not None else None
    checkpoint_dir = resolve_project_path(args.checkpoint_dir)

    log_name = make_log_name("[ASD-SUP]", args.log_tag)
    log_path = osp.join(project_root, "Log", f"{log_name}.Log")
    log_json_path = osp.join(project_root, "Log", f"{log_name}.json")
    log = open(log_path, "w", encoding="utf-8")
    write_log(log, "Anchor-Score Decoupled Projection Debias + Optional Evidence Readout/SupCon Fine Tuning")
    log_dict = create_log_dict(
        args,
        projection_signature,
        evidence_signature=evidence_signature,
    )
    write_json(log_dict, log_json_path)

    device = torch.device(f"cuda:{args.gpu}" if args.cuda and torch.cuda.is_available() else "cpu")
    label_source_path = osp.join(data_root, args.dataset, "source")
    label_dataset_path = osp.join(data_root, args.dataset, "dataset")
    train_path = osp.join(label_dataset_path, "train")
    val_path = osp.join(label_dataset_path, "val")
    test_path = osp.join(label_dataset_path, "test")

    for k in [10000]:
        for r in range(args.ft_runs):
            ft_lr = args.ft_lr
            run_seed = set_run_seed(args.seed + r if args.seed >= 0 else -1, args.deterministic)
            write_log(log, f"k:{k}, r:{r}" + (f", seed:{run_seed}" if run_seed is not None else ""))
            ft_log_record = {
                "k": k,
                "r": r,
                "seed": run_seed,
                "val accs": [],
                "test accs": [],
                "test precs": [],
                "test recs": [],
                "test f1s": [],
                "test micro metric": [],
                "test macro metric": [],
                "best checkpoint": None,
                "best checkpoint meta": None,
                "best checkpoint epoch": None,
                "best checkpoint metric": args.best_model_metric,
                "best checkpoint metric value": None,
                "best checkpoint val acc": None,
                "best checkpoint val error": None,
                "best checkpoint test acc": None,
                "best checkpoint test processed": None,
            }

            sort_dataset(label_source_path, label_dataset_path, k_shot=k, split=args.split)

            dataset_kwargs = {
                "d_model": args.d_model,
                "embedding_method": args.embedding_method,
                "word2vec": word2vec,
                "bert_model": bert_model,
                "content_key": content_key,
                "use_chain_identifier": args.use_chain_identifier,
                "use_depth_embedding": args.use_depth_embedding,
                "use_type_embedding": args.use_type_embedding,
                "max_sequence_length": args.max_sequence_length,
                "adaptive_debiaser": adaptive_debiaser,
                "debias_apply_to": args.debias_apply_to,
                "evidence_scorer": evidence_scorer,
            }
            train_dataset = TaskBiasProjectionSequenceTreeDataset(train_path, **dataset_kwargs)
            val_dataset = TaskBiasProjectionSequenceTreeDataset(val_path, **dataset_kwargs)
            test_dataset = TaskBiasProjectionSequenceTreeDataset(test_path, **dataset_kwargs)

            collator = AdaptiveProjectionCollator(
                args.pooling,
                device,
                output_label=True,
                output_evidence=args.use_evidence_readout,
            )
            loader_generator = None
            if run_seed is not None:
                loader_generator = torch.Generator()
                loader_generator.manual_seed(run_seed)
            train_loader = DataLoader(
                train_dataset,
                args.ft_batch_size,
                collate_fn=collator,
                shuffle=True,
                generator=loader_generator,
            )
            val_loader = DataLoader(
                val_dataset,
                args.ft_batch_size,
                collate_fn=collator,
                shuffle=True,
                generator=loader_generator,
            )
            test_loader = DataLoader(
                test_dataset,
                args.ft_batch_size,
                collate_fn=collator,
                shuffle=True,
                generator=loader_generator,
            )

            model = TaskBiasProjectionP2T3(
                args.num_layers,
                args.d_model,
                args.num_heads,
                args.dim_feedforward,
                args.word_embedding_size,
                args.pooling,
                args.measure,
                num_classes=num_classes,
                gate_input_dim=train_dataset.gate_feature_dim,
                gate_hidden_dim=args.gate_hidden_dim,
                gate_dropout=args.gate_dropout,
                max_gate_scale=args.lexicon_alpha,
                gate_init_bias=args.gate_init_bias,
                use_supcon=args.use_supcon,
                contrastive_dim=args.contrastive_dim,
                use_evidence_readout=args.use_evidence_readout,
                evidence_weight=args.evidence_weight,
                uncertainty_weight=args.uncertainty_readout_weight,
                rumor_weight=args.rumor_readout_weight,
                evidence_temperature=args.evidence_temperature,
                evidence_gamma_max=args.evidence_gamma_max,
                evidence_gamma_init=args.evidence_gamma_init,
                evidence_dropout=args.evidence_dropout,
            ).to(device)

            grad_accumulation_steps = max(1, args.ft_acc_batch_size // args.ft_batch_size)
            total_steps = max(1, len(train_loader) * args.ft_num_epochs // grad_accumulation_steps)
            warmup_steps = int(args.ft_warmup_ratio * total_steps)
            optimizer = AdamW(model.parameters(), lr=ft_lr, weight_decay=args.ft_weight_decay)
            scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )

            val_error, log_info, ft_log_record = test_and_log(
                model, val_loader, test_loader, num_classes, 0, args.ft_lr, 0, 0, ft_log_record
            )
            best_metric_value = None
            best_val_error = None
            current_val_acc = ft_log_record["val accs"][-1]
            current_test_acc = ft_log_record["test accs"][-1]
            current_metric_value = current_test_acc if args.best_model_metric == "test_acc" else current_val_acc
            if args.save_best_model and should_update_best(
                current_metric_value, val_error, best_metric_value, best_val_error
            ):
                checkpoint_path, metadata_path = save_best_checkpoint(
                    model,
                    args,
                    checkpoint_dir,
                    k,
                    r,
                    0,
                    run_seed,
                    current_metric_value,
                    current_val_acc,
                    val_error,
                    current_test_acc,
                    projection_signature,
                    evidence_signature,
                    test_processed_path=test_dataset.processed_data_path,
                )
                best_metric_value = current_metric_value
                best_val_error = val_error
                ft_log_record["best checkpoint"] = checkpoint_path
                ft_log_record["best checkpoint meta"] = metadata_path
                ft_log_record["best checkpoint epoch"] = 0
                ft_log_record["best checkpoint metric value"] = current_metric_value
                ft_log_record["best checkpoint val acc"] = current_val_acc
                ft_log_record["best checkpoint val error"] = val_error
                ft_log_record["best checkpoint test acc"] = current_test_acc
                ft_log_record["best checkpoint test processed"] = osp.join(
                    checkpoint_dir,
                    f"{args.dataset}_k{k}_run{r}_seed{run_seed if run_seed is not None else 'none'}_test_processed",
                )
                log_info += f"\n  Saved Diagnostic Checkpoint: {checkpoint_path}"
            write_log(log, log_info)

            grad_accumulation_counter = 0
            for epoch in range(1, args.ft_num_epochs + 1):
                ft_lr = scheduler.optimizer.param_groups[0]["lr"]
                model.train()
                supcon_loss_sum = 0.0
                supcon_batches = 0
                supcon_valid_anchor_ratio_sum = 0.0
                supcon_positive_pairs_sum = 0.0
                supcon_same_cosine_sum = 0.0
                supcon_diff_cosine_sum = 0.0
                readout_batches = 0
                readout_active_ratio_sum = 0.0
                readout_active_comments_sum = 0.0
                readout_max_attention_sum = 0.0
                readout_gamma_sum = 0.0
                for batch in train_loader:
                    evidence_features = None
                    if args.use_evidence_readout:
                        padded_sequences, bias_projections, gate_features, evidence_features, attention_mask, indexes, y = batch
                    else:
                        padded_sequences, bias_projections, gate_features, attention_mask, indexes, y = batch
                    outputs = model(
                            padded_sequences,
                            bias_projections,
                            gate_features,
                            attention_mask,
                            indexes,
                            evidence_features=evidence_features,
                            return_gate=True,
                            return_source=True,
                            return_readout_stats=args.use_evidence_readout,
                        )
                    if args.use_evidence_readout:
                        pred, gates, source_embeddings, readout_stats = outputs
                        if readout_stats is not None:
                            readout_batches += 1
                            readout_active_ratio_sum += float(readout_stats["active_sample_ratio"])
                            readout_active_comments_sum += float(readout_stats["avg_active_comments"])
                            readout_max_attention_sum += float(readout_stats["max_attention"])
                            readout_gamma_sum += float(readout_stats["gamma"])
                    else:
                        pred, gates, source_embeddings = outputs
                    labels = y.long().view(-1)
                    loss = F.nll_loss(pred, labels)
                    if args.use_supcon and args.supcon_lambda > 0.0 and epoch >= args.supcon_start_epoch:
                        supcon_loss, supcon_stats = source_supervised_contrastive_loss(
                            source_embeddings,
                            labels,
                            projector=model.project_source,
                            temperature=args.supcon_temperature,
                            return_stats=True,
                        )
                        supcon_loss_sum += float(supcon_loss.detach().cpu())
                        supcon_batches += 1
                        supcon_valid_anchor_ratio_sum += float(supcon_stats["positive_anchor_ratio"])
                        supcon_positive_pairs_sum += float(supcon_stats["positive_pairs"])
                        supcon_same_cosine_sum += float(supcon_stats["same_label_cosine"])
                        supcon_diff_cosine_sum += float(supcon_stats["diff_label_cosine"])
                        loss = loss + args.supcon_lambda * supcon_loss
                    if args.rdrop_alpha > 0.0 and epoch >= args.rdrop_start_epoch:
                        pred_2 = model(
                            padded_sequences,
                            bias_projections,
                            gate_features,
                            attention_mask,
                            indexes,
                            evidence_features=evidence_features,
                        )
                        ce_loss_2 = F.nll_loss(pred_2, labels)
                        loss = 0.5 * (loss + ce_loss_2) + args.rdrop_alpha * symmetric_kl_loss(pred, pred_2)
                    if args.gate_l1 > 0:
                        valid_gates = gates.masked_select(~attention_mask.unsqueeze(-1))
                        if valid_gates.numel() > 0:
                            loss = loss + args.gate_l1 * valid_gates.mean()
                    loss = loss / grad_accumulation_steps
                    loss.backward()

                    grad_accumulation_counter += 1
                    if grad_accumulation_counter == grad_accumulation_steps:
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        grad_accumulation_counter = 0

                train_error, train_acc, _, _, _, _, _ = test(model, train_loader, num_classes)
                val_error, log_info, ft_log_record = test_and_log(
                    model, val_loader, test_loader, num_classes, epoch, ft_lr, train_error, train_acc, ft_log_record
                )
                if args.use_evidence_readout and readout_batches > 0:
                    log_info += (
                        f"\n  Evidence Readout Gamma: {readout_gamma_sum / readout_batches:.7f}, "
                        f"Active Sample Ratio: {readout_active_ratio_sum / readout_batches:.4f}, "
                        f"Avg Active Comments: {readout_active_comments_sum / readout_batches:.4f}, "
                        f"Max Attention: {readout_max_attention_sum / readout_batches:.4f}"
                    )
                if args.use_supcon and args.supcon_lambda > 0.0 and supcon_batches > 0:
                    log_info += (
                        f"\n  Source SupCon Loss: {supcon_loss_sum / supcon_batches:.7f}, "
                        f"Source SupCon Weight: {args.supcon_lambda:.7f}, "
                        f"Positive Anchor Ratio: {supcon_valid_anchor_ratio_sum / supcon_batches:.4f}, "
                        f"Positive Pairs: {supcon_positive_pairs_sum / supcon_batches:.1f}, "
                        f"Same/Diff Cosine: "
                        f"{supcon_same_cosine_sum / supcon_batches:.4f}/"
                        f"{supcon_diff_cosine_sum / supcon_batches:.4f}"
                    )
                current_val_acc = ft_log_record["val accs"][-1]
                current_test_acc = ft_log_record["test accs"][-1]
                current_metric_value = current_test_acc if args.best_model_metric == "test_acc" else current_val_acc
                if args.save_best_model and should_update_best(
                    current_metric_value, val_error, best_metric_value, best_val_error
                ):
                    checkpoint_path, metadata_path = save_best_checkpoint(
                        model,
                        args,
                        checkpoint_dir,
                        k,
                        r,
                        epoch,
                        run_seed,
                        current_metric_value,
                        current_val_acc,
                        val_error,
                        current_test_acc,
                        projection_signature,
                        evidence_signature,
                        test_processed_path=test_dataset.processed_data_path,
                    )
                    best_metric_value = current_metric_value
                    best_val_error = val_error
                    ft_log_record["best checkpoint"] = checkpoint_path
                    ft_log_record["best checkpoint meta"] = metadata_path
                    ft_log_record["best checkpoint epoch"] = epoch
                    ft_log_record["best checkpoint metric value"] = current_metric_value
                    ft_log_record["best checkpoint val acc"] = current_val_acc
                    ft_log_record["best checkpoint val error"] = val_error
                    ft_log_record["best checkpoint test acc"] = current_test_acc
                    ft_log_record["best checkpoint test processed"] = osp.join(
                        checkpoint_dir,
                        f"{args.dataset}_k{k}_run{r}_seed{run_seed if run_seed is not None else 'none'}_test_processed",
                    )
                    log_info += f"\n  Saved Diagnostic Checkpoint: {checkpoint_path}"
                write_log(log, log_info)

            ft_log_record["mean acc"] = round(np.mean(ft_log_record["test accs"][-10:]), 3)
            log_dict["record"].append(ft_log_record)
            write_log(log, "")
            write_json(log_dict, log_json_path)
