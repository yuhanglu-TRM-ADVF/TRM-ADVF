# -*- coding: utf-8 -*-
import json
import os
import os.path as osp

import torch
from torch.utils.data import Dataset

from utils import (
    get_depth_embedding_matrix,
    get_gaussian_orthogonal_random_matrix,
    get_type_embedding_matrix,
    get_word2vec_embedding,
)


class TaskBiasProjectionSequenceTreeDataset(Dataset):
    def __init__(self, data_path, d_model, embedding_method, word2vec, bert_model, content_key, use_chain_identifier,
                 use_depth_embedding, use_type_embedding, max_sequence_length, adaptive_debiaser,
                 debias_apply_to="comment", evidence_scorer=None, chunk_size=256, preload_num=128):
        self.embedding_method = embedding_method
        self.word2vec = word2vec
        self.bert_model = bert_model
        self.content_key = content_key

        self.d_model = d_model
        self.use_chain_identifier = use_chain_identifier
        self.use_depth_embedding = use_depth_embedding
        self.use_type_embedding = use_type_embedding
        self.max_chain_identifier = self.d_model
        self.max_sequence_length = max_sequence_length
        self.chain_identifier_matrix = get_gaussian_orthogonal_random_matrix(d_model)
        self.depth_embedding_matrix = get_depth_embedding_matrix(d_model)
        self.type_embedding_matrix = get_type_embedding_matrix(d_model)

        self.adaptive_debiaser = adaptive_debiaser
        if debias_apply_to not in {"comment", "source", "all"}:
            raise ValueError("debias_apply_to must be one of: comment, source, all")
        self.debias_apply_to = debias_apply_to
        self.evidence_scorer = evidence_scorer
        self.gate_feature_setting = "taskbias_gate_text_only_v1"
        self.gate_feature_dim = adaptive_debiaser.lexical_feature_dim + 2

        self.data_path = data_path
        self.raw_path = osp.join(data_path, "raw")
        tokenization_setting = "wc" if content_key == "word content" else "ct"
        prior_setting = "".join(["C" if use_chain_identifier else "", "D" if use_depth_embedding else "",
                                 "T" if use_type_embedding else ""])
        debias_setting = (
            f"taskbiasproj_{self.adaptive_debiaser.signature()}_"
            f"{self.gate_feature_setting}_apply_{self.debias_apply_to}"
        )
        if self.evidence_scorer is not None:
            debias_setting += f"_evread_{self.evidence_scorer.signature()}"
        self.processed_data_path = osp.join(
            data_path,
            "processed",
            f"{d_model}_{embedding_method}_{tokenization_setting}_{prior_setting}_{debias_setting}",
        )

        self.chunk_size = chunk_size
        self.preload_num = preload_num
        if not osp.exists(self.processed_data_path):
            self.load_data()

        self.features_files = sorted(os.listdir(self.processed_data_path))
        self.lengths = []
        self.preloaded_features = []

        for file in self.features_files[:preload_num]:
            features = torch.load(os.path.join(self.processed_data_path, file))
            self.lengths.append(len(features))
            self.preloaded_features.append(features)

        for file in self.features_files[preload_num:]:
            features = torch.load(os.path.join(self.processed_data_path, file))
            self.lengths.append(len(features))

    def _text_gate_features(self, text, embedding, projection):
        embedding_norm = torch.norm(embedding).item()
        projection_norm = torch.norm(projection).item()
        projection_ratio = projection_norm / max(embedding_norm, 1e-12)
        token_count = len([token for token in str(text).split() if token])
        text_len_norm = min(float(token_count) / 100.0, 1.0)
        return torch.tensor([projection_ratio, text_len_norm], dtype=torch.float)

    def _node_tensors(self, text, chain_id, depth, node_type, is_source=False):
        x = get_word2vec_embedding(self.word2vec, text)
        apply_debias = (
            self.debias_apply_to == "all"
            or (self.debias_apply_to == "source" and is_source)
            or (self.debias_apply_to == "comment" and not is_source)
        )
        if apply_debias:
            projection, bias_score, lexical_features = self.adaptive_debiaser.projection_and_features(text, x)
        else:
            projection = torch.zeros_like(x)
            bias_score = 0.0
            lexical_features = torch.zeros(self.adaptive_debiaser.lexical_feature_dim, dtype=torch.float)
        text_features = self._text_gate_features(text, x, projection)
        gate_features = torch.cat([lexical_features, text_features], dim=0).view(1, -1)
        if self.evidence_scorer is not None:
            evidence_features = self.evidence_scorer.score_text(text).view(1, -1)
        else:
            evidence_features = None
        return x, projection, gate_features, bias_score, evidence_features

    def _append_node(
            self, x_list, projection_list, gate_feature_list, bias_scores, evidence_feature_list,
            text, chain_id, depth, node_type, is_source=False):
        x, projection, gate_features, bias_score, evidence_features = self._node_tensors(
            text, chain_id, depth, node_type, is_source=is_source)
        x_list.append(x)
        projection_list.append(projection)
        gate_feature_list.append(gate_features)
        bias_scores.append(float(bias_score))
        if evidence_feature_list is not None:
            evidence_feature_list.append(evidence_features)

    def load_data(self):
        print("loading TaskBias projection-debiased data...", flush=True)
        os.makedirs(self.processed_data_path)

        data = []
        chunk_num = 0
        for file_name in os.listdir(self.raw_path):
            if not file_name.endswith(".json"):
                continue
            file_path = osp.join(self.raw_path, file_name)
            post = json.load(open(file_path, "r", encoding="utf-8"))
            one_data = {"label": post["source"]["label"]} if "label" in post["source"].keys() else {}
            chain_identifier_list = []
            depth_list = []
            type_list = []
            level1_index = []
            bias_scores = []
            x_list = []
            projection_list = []
            gate_feature_list = []
            evidence_feature_list = [] if self.evidence_scorer is not None else None

            source = post["source"]
            self._append_node(
                x_list,
                projection_list,
                gate_feature_list,
                bias_scores,
                evidence_feature_list,
                source[self.content_key],
                source["chain identifier"],
                source["depth"],
                source["type"],
                is_source=True,
            )
            chain_identifier_list.append(source["chain identifier"])
            depth_list.append(source["depth"])
            type_list.append(source["type"])
            level1_index.append(0)

            deep_conversations = post["comment"]["deep conversation"]
            for chain in deep_conversations:
                if chain["chain identifier"] > self.max_chain_identifier - 1 or len(
                        chain_identifier_list) > self.max_sequence_length:
                    break
                level1_index.append(len(chain_identifier_list))
                for comment in chain["comments"][:40]:
                    self._append_node(
                        x_list,
                        projection_list,
                        gate_feature_list,
                        bias_scores,
                        evidence_feature_list,
                        comment[self.content_key],
                        chain["chain identifier"],
                        comment["depth"],
                        chain["type"],
                    )
                    chain_identifier_list.append(chain["chain identifier"])
                    depth_list.append(comment["depth"])
                    type_list.append(chain["type"])

            shallow_conversations = post["comment"]["shallow conversation"]
            for comment in shallow_conversations:
                if comment["chain identifier"] > self.max_chain_identifier - 1 or len(
                        chain_identifier_list) > self.max_sequence_length:
                    break
                level1_index.append(len(chain_identifier_list))
                self._append_node(
                    x_list,
                    projection_list,
                    gate_feature_list,
                    bias_scores,
                    evidence_feature_list,
                    comment[self.content_key],
                    comment["chain identifier"],
                    comment["depth"],
                    comment["type"],
                )
                chain_identifier_list.append(comment["chain identifier"])
                depth_list.append(comment["depth"])
                type_list.append(comment["type"])

            x = torch.cat(x_list, dim=0)
            bias_projection = torch.cat(projection_list, dim=0)
            gate_features = torch.cat(gate_feature_list, dim=0)
            if evidence_feature_list is not None:
                evidence_features = torch.cat(evidence_feature_list, dim=0)

            if self.use_chain_identifier:
                x = x + self.chain_identifier_matrix[torch.tensor(chain_identifier_list)]
            if self.use_depth_embedding:
                x = x + self.depth_embedding_matrix[torch.tensor(depth_list)]
            if self.use_type_embedding:
                x = x + self.type_embedding_matrix[torch.tensor(type_list)]

            one_data["x"] = x
            one_data["bias_projection"] = bias_projection
            one_data["gate_features"] = gate_features
            if evidence_feature_list is not None:
                one_data["evidence_features"] = evidence_features
            one_data["bias_scores"] = torch.tensor(bias_scores, dtype=torch.float)
            one_data["level1_index"] = torch.tensor(level1_index)
            one_data["pooling_index"] = torch.tensor(chain_identifier_list)
            data.append(one_data)

            if len(data) == self.chunk_size:
                torch.save(data, osp.join(self.processed_data_path, f"{chunk_num}.pt"))
                data = []
                chunk_num += 1

        if len(data) > 0:
            torch.save(data, osp.join(self.processed_data_path, f"{chunk_num}.pt"))

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, index):
        for i, length in enumerate(self.lengths):
            if index < length:
                if i < self.preload_num:
                    features = self.preloaded_features[i]
                else:
                    features_file = os.path.join(self.processed_data_path, self.features_files[i])
                    features = torch.load(features_file)
                return features[index]
            index -= length
        raise IndexError(index)
