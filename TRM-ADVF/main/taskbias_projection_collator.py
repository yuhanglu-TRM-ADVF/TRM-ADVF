# -*- coding: utf-8 -*-
import torch
from torch.nn.utils.rnn import pad_sequence


class AdaptiveProjectionCollator:
    def __init__(self, pooling, device, output_label=False, output_bias=False, output_evidence=False, padding_value=0):
        self.pooling = pooling
        self.device = device
        self.output_label = output_label
        self.output_bias = output_bias
        self.output_evidence = output_evidence
        self.padding_value = padding_value

    def __call__(self, batch):
        sequences = [example["x"] for example in batch]
        projections = [example["bias_projection"] for example in batch]
        gate_features = [example["gate_features"] for example in batch]
        if self.pooling == "level1":
            pooling_key = "level1_index"
        elif self.pooling == "mean":
            pooling_key = "pooling_index"
        else:
            raise ValueError(f"Unsupported pooling mode: {self.pooling}")

        indexes = [example[pooling_key].to(self.device) for example in batch]
        padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=self.padding_value).to(self.device)
        padded_projections = pad_sequence(projections, batch_first=True, padding_value=0).to(self.device)
        padded_gate_features = pad_sequence(gate_features, batch_first=True, padding_value=0).to(self.device)
        attention_mask = (padded_sequences == 0).all(dim=-1).to(self.device)

        outputs = [padded_sequences, padded_projections, padded_gate_features]

        if self.output_evidence:
            evidence_features = [example["evidence_features"] for example in batch]
            padded_evidence_features = pad_sequence(evidence_features, batch_first=True, padding_value=0).to(self.device)
            outputs.append(padded_evidence_features)

        outputs += [attention_mask, indexes]

        if self.output_label:
            labels = torch.tensor([example["label"] for example in batch]).to(self.device)
            outputs.append(labels)

        if self.output_bias:
            bias_scores = [example["bias_scores"] for example in batch]
            padded_bias_scores = pad_sequence(bias_scores, batch_first=True, padding_value=0).to(self.device)
            outputs.append(padded_bias_scores)

        return tuple(outputs)
