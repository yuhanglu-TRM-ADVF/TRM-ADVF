# -*- coding: utf-8 -*-
import torch.nn as nn
import torch.nn.functional as F

from model import P2T3
from evidence_readout import EvidenceReadout


class TaskBiasProjectionP2T3(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, dim_feedforward, word_embedding_size, pooling, measure,
                 num_classes, gate_input_dim, gate_hidden_dim=32, gate_dropout=0.1, max_gate_scale=0.1,
                 gate_init_bias=-1.0, use_supcon=False, contrastive_dim=128,
                 use_evidence_readout=False, evidence_weight=1.0, uncertainty_weight=0.7, rumor_weight=0.5,
                 evidence_temperature=1.0, evidence_gamma_max=0.1, evidence_gamma_init=-5.0,
                 evidence_dropout=0.1):
        super().__init__()
        self.encoder = P2T3(num_layers, d_model, num_heads, dim_feedforward, word_embedding_size, pooling, measure)
        self.encoder.lin_class = nn.Linear(d_model, num_classes)
        self.max_gate_scale = float(max_gate_scale)
        self.use_supcon = bool(use_supcon)
        self.use_evidence_readout = bool(use_evidence_readout)

        self.gate = nn.Sequential(
            nn.Linear(gate_input_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Dropout(gate_dropout),
            nn.Linear(gate_hidden_dim, 1),
        )
        if self.use_supcon:
            self.contrastive_projector = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, contrastive_dim),
            )
        else:
            self.contrastive_projector = None
        if self.use_evidence_readout:
            self.evidence_readout = EvidenceReadout(
                d_model=d_model,
                evidence_weight=evidence_weight,
                uncertainty_weight=uncertainty_weight,
                rumor_weight=rumor_weight,
                temperature=evidence_temperature,
                gamma_max=evidence_gamma_max,
                gamma_init=evidence_gamma_init,
                dropout=evidence_dropout,
            )
        else:
            self.evidence_readout = None
        self._init_gate(gate_init_bias)

    def _init_gate(self, gate_init_bias):
        final_linear = self.gate[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.constant_(final_linear.bias, float(gate_init_bias))

    def project_source(self, source_embeddings):
        if self.contrastive_projector is None:
            raise RuntimeError("Source contrastive projector is disabled. Set --use_supcon True to enable it.")
        return self.contrastive_projector(source_embeddings)

    def gated_sequences(self, padded_sequences, bias_projections, gate_features, attention_mask=None):
        gate = self.gate(gate_features).sigmoid()
        if attention_mask is not None:
            gate = gate.masked_fill(attention_mask.unsqueeze(-1), 0.0)
        debiased_sequences = padded_sequences - self.max_gate_scale * gate * bias_projections
        return debiased_sequences, gate

    def encode_source(self, padded_sequences, bias_projections, gate_features, attention_mask,
                      evidence_features=None, return_readout_stats=False):
        debiased_sequences, gate = self.gated_sequences(
            padded_sequences,
            bias_projections,
            gate_features,
            attention_mask,
        )
        node_embeddings = self.encoder.transformer_encoder(debiased_sequences, src_key_padding_mask=attention_mask)
        source_embeddings = node_embeddings[:, 0, :]
        readout_stats = None
        if self.evidence_readout is not None:
            if evidence_features is None:
                raise ValueError("evidence_features must be provided when evidence readout is enabled.")
            evidence_output = self.evidence_readout(
                node_embeddings,
                evidence_features,
                attention_mask=attention_mask,
                return_stats=return_readout_stats,
            )
            if return_readout_stats:
                evidence_embeddings, readout_stats = evidence_output
            else:
                evidence_embeddings = evidence_output
            source_embeddings = source_embeddings + self.evidence_readout.gamma() * evidence_embeddings
        return source_embeddings, gate, readout_stats

    def forward(self, padded_sequences, bias_projections, gate_features, attention_mask, indexes,
                evidence_features=None, return_gate=False, return_source=False, return_readout_stats=False):
        source_embeddings, gate, readout_stats = self.encode_source(
            padded_sequences,
            bias_projections,
            gate_features,
            attention_mask,
            evidence_features=evidence_features,
            return_readout_stats=return_readout_stats,
        )
        predictions = self.encoder.lin_class(source_embeddings)
        predictions = F.log_softmax(predictions, dim=-1)
        outputs = [predictions]
        if return_gate:
            outputs.append(gate)
        if return_source:
            outputs.append(source_embeddings)
        if return_readout_stats:
            outputs.append(readout_stats)
        if len(outputs) == 1:
            return predictions
        return tuple(outputs)
