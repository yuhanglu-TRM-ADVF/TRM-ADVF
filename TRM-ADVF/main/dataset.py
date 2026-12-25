# -*- coding: utf-8 -*-
# @File    : dataset.py
# @Note    : P2T3 dataset with task-rumor lexicon guided node embedding enhancement.
#
# This file is designed to be placed at:
#     dataset.py
#
# It keeps the original P2T3 data flow unchanged except one point:
#     after generating each node Word2Vec text embedding,
#     before adding chain/depth/type structural embeddings,
#     it applies task-rumor lexicon guided node enhancement.
#
# It does NOT modify model.py, collator.py, Transformer, classifier, or training loop.
# It does NOT retrain Word2Vec. It reuses the existing saved Word2Vec model loaded by main.

import os
import os.path as osp
import json
import torch
import random
from torch.utils.data import Dataset, IterableDataset

from utils import (
    get_word2vec_embedding,
    get_gaussian_orthogonal_random_matrix,
    get_depth_embedding_matrix,
    get_type_embedding_matrix,
)
from taskrumor_lexicon import TaskRumorLexicon


class SequenceTreeDataset(Dataset):
    def __init__(
        self,
        data_path,
        d_model,
        embedding_method,
        word2vec,
        bert_model,
        content_key,
        use_chain_identifier,
        use_depth_embedding,
        use_type_embedding,
        max_sequence_length,
        chunk_size=256,
        preload_num=128,
        taskrumor_lexicon_dir='',
        lexicon_alpha=0.3,
        source_lexicon_scale=0.5,
        comment_lexicon_scale=1.0,
        lexicon_boost_norm_cap=0.3,
        lexicon_version='v1',
        lexicon_min_term_len_for_phrase_match=2,
        strict_lexicon=True,
    ):
        # word embedding
        self.embedding_method = embedding_method
        self.word2vec = word2vec  # original P2T3 Word2Vec object
        self.bert_model = bert_model
        self.content_key = content_key

        # hyperparameters
        self.d_model = d_model
        self.use_chain_identifier = use_chain_identifier
        self.use_depth_embedding = use_depth_embedding
        self.use_type_embedding = use_type_embedding
        self.max_chain_identifier = self.d_model
        self.max_sequence_length = max_sequence_length
        self.chain_identifier_matrix = get_gaussian_orthogonal_random_matrix(d_model)
        self.depth_embedding_matrix = get_depth_embedding_matrix(d_model)
        self.type_embedding_matrix = get_type_embedding_matrix(d_model)

        # task-rumor lexicon enhancement config
        self.taskrumor_lexicon_dir = taskrumor_lexicon_dir
        self.lexicon_alpha = float(lexicon_alpha)
        self.source_lexicon_scale = float(source_lexicon_scale)
        self.comment_lexicon_scale = float(comment_lexicon_scale)
        self.lexicon_boost_norm_cap = float(lexicon_boost_norm_cap)
        self.lexicon_version = str(lexicon_version)
        self.lexicon_min_term_len_for_phrase_match = int(lexicon_min_term_len_for_phrase_match)
        self.strict_lexicon = bool(strict_lexicon)

        if self.embedding_method != 'word2vec':
            raise ValueError(
                'This dataset implementation currently supports only embedding_method=word2vec, '
                f'but got embedding_method={self.embedding_method}'
            )
        if self.word2vec is None:
            raise ValueError('word2vec is None. Task-rumor lexicon enhancement requires the existing Word2Vec model.')

        self.taskrumor_lexicon = TaskRumorLexicon(
            lexicon_dir=self.taskrumor_lexicon_dir,
            alpha=self.lexicon_alpha,
            source_scale=self.source_lexicon_scale,
            comment_scale=self.comment_lexicon_scale,
            boost_norm_cap=self.lexicon_boost_norm_cap,
            min_term_len_for_phrase_match=self.lexicon_min_term_len_for_phrase_match,
            strict=self.strict_lexicon,
            verbose=True,
        )

        # path
        self.data_path = data_path
        self.raw_path = osp.join(data_path, 'raw')
        tokenization_setting = 'wc' if content_key == 'word content' else 'ct'
        prior_setting = ''.join([
            'C' if use_chain_identifier else '',
            'D' if use_depth_embedding else '',
            'T' if use_type_embedding else '',
        ])

        tre_setting = self._build_tre_cache_tag()
        self.processed_data_path = osp.join(
            data_path,
            'processed',
            f'{d_model}_{embedding_method}_{tokenization_setting}_{prior_setting}_{tre_setting}',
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

    @staticmethod
    def _fmt_float(value):
        """Format float for a stable cache directory name."""
        text = f'{float(value):.6g}'
        return text.replace('-', 'm').replace('.', 'p')

    def _build_tre_cache_tag(self):
        return (
            f'TRE_{self.lexicon_version}'
            f'_h{self.taskrumor_lexicon.signature()}'
            f'_a{self._fmt_float(self.lexicon_alpha)}'
            f'_src{self._fmt_float(self.source_lexicon_scale)}'
            f'_com{self._fmt_float(self.comment_lexicon_scale)}'
            f'_cap{self._fmt_float(self.lexicon_boost_norm_cap)}'
            f'_mlen{self.lexicon_min_term_len_for_phrase_match}'
        )

    def _get_enhanced_embedding(self, text, role):
        """
        Generate original P2T3 Word2Vec node embedding, then apply task-rumor lexicon enhancement.

        The returned shape remains [1, d_model], so original collator/model/training loop do not need changes.
        """
        base_x = get_word2vec_embedding(self.word2vec, text)
        enhanced_x = self.taskrumor_lexicon.enhance_embedding(
            text=text,
            base_embedding=base_x,
            word2vec=self.word2vec,
            role=role,
        )
        return enhanced_x

    def load_data(self):
        print(f'loading data with task-rumor lexicon enhancement: {self.processed_data_path}', flush=True)
        os.makedirs(self.processed_data_path)

        self.data = []
        self.chunk_num = 0
        raw_files = [file_name for file_name in os.listdir(self.raw_path) if file_name.endswith('.json')]
        processed_count = 0
        for i, file_name in enumerate(raw_files):
            file_path = osp.join(self.raw_path, file_name)
            post = json.load(open(file_path, 'r', encoding='utf-8'))
            one_data = {'label': post['source']['label']} if 'label' in post['source'].keys() else {}
            chain_identifier_list = []
            depth_list = []
            type_list = []
            level1_index = []

            # process source
            x = self._get_enhanced_embedding(post['source'][self.content_key], role='source')
            chain_identifier_list.append(post['source']['chain identifier'])
            depth_list.append(post['source']['depth'])
            type_list.append(post['source']['type'])
            level1_index.append(0)

            # process deep conversation
            deep_conversations = post['comment']['deep conversation']
            for chain in deep_conversations:
                if chain['chain identifier'] > self.max_chain_identifier - 1 or len(
                        chain_identifier_list) > self.max_sequence_length:
                    break
                level1_index.append(len(chain_identifier_list))
                for comment in chain['comments'][:40]:
                    c_x = self._get_enhanced_embedding(comment[self.content_key], role='comment')
                    x = torch.cat((x, c_x), dim=0)
                    chain_identifier_list.append(chain['chain identifier'])
                    depth_list.append(comment['depth'])
                    type_list.append(chain['type'])

            # process shallow conversation
            shallow_conversations = post['comment']['shallow conversation']
            for comment in shallow_conversations:
                if comment['chain identifier'] > self.max_chain_identifier - 1 or len(
                        chain_identifier_list) > self.max_sequence_length:
                    break
                level1_index.append(len(chain_identifier_list))
                c_x = self._get_enhanced_embedding(comment[self.content_key], role='comment')
                x = torch.cat((x, c_x), dim=0)
                chain_identifier_list.append(comment['chain identifier'])
                depth_list.append(comment['depth'])
                type_list.append(comment['type'])

            # Keep original P2T3 order:
            # text embedding enhancement first, then add structural embeddings.
            if self.use_chain_identifier:
                x = x + self.chain_identifier_matrix[torch.tensor(chain_identifier_list)]
            if self.use_depth_embedding:
                x = x + self.depth_embedding_matrix[torch.tensor(depth_list)]
            if self.use_type_embedding:
                x = x + self.type_embedding_matrix[torch.tensor(type_list)]

            one_data['x'] = x
            one_data['level1_index'] = torch.tensor(level1_index)
            one_data['pooling_index'] = torch.tensor(chain_identifier_list)

            self.data.append(one_data)
            processed_count += 1

            if len(self.data) == self.chunk_size:
                torch.save(self.data, osp.join(self.processed_data_path, f'{self.chunk_num}.pt'))
                self.data = []
                self.chunk_num += 1

        if len(self.data) > 0:
            torch.save(self.data, osp.join(self.processed_data_path, f'{self.chunk_num}.pt'))
            self.chunk_num += 1
        print(
                f'[Dataset] raw json files: {len(raw_files)}, processed samples: {processed_count}, '
            f'chunks saved: {self.chunk_num}, chunk_size: {self.chunk_size}',
            flush=True,
        )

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


class IterableSequenceTreeDataset(IterableDataset):
    def __init__(
        self,
        data_path,
        d_model,
        embedding_method,
        word2vec,
        bert_model,
        content_key,
        use_chain_identifier,
        use_depth_embedding,
        use_type_embedding,
        max_sequence_length,
        taskrumor_lexicon_dir='',
        lexicon_alpha=0.3,
        source_lexicon_scale=0.5,
        comment_lexicon_scale=1.0,
        lexicon_boost_norm_cap=0.3,
        lexicon_min_term_len_for_phrase_match=2,
        strict_lexicon=True,
    ):
        # word embedding
        self.embedding_method = embedding_method
        self.word2vec = word2vec
        self.bert_model = bert_model
        self.content_key = content_key

        # hyperparameters
        self.d_model = d_model
        self.use_chain_identifier = use_chain_identifier
        self.use_depth_embedding = use_depth_embedding
        self.use_type_embedding = use_type_embedding
        self.max_chain_identifier = self.d_model
        self.max_sequence_length = max_sequence_length
        self.chain_identifier_matrix = get_gaussian_orthogonal_random_matrix(d_model)
        self.depth_embedding_matrix = get_depth_embedding_matrix(d_model)
        self.type_embedding_matrix = get_type_embedding_matrix(d_model)

        if self.embedding_method != 'word2vec':
            raise ValueError(
                'This dataset implementation currently supports only embedding_method=word2vec, '
                f'but got embedding_method={self.embedding_method}'
            )
        if self.word2vec is None:
            raise ValueError('word2vec is None. Task-rumor lexicon enhancement requires the existing Word2Vec model.')

        self.taskrumor_lexicon = TaskRumorLexicon(
            lexicon_dir=taskrumor_lexicon_dir,
            alpha=lexicon_alpha,
            source_scale=source_lexicon_scale,
            comment_scale=comment_lexicon_scale,
            boost_norm_cap=lexicon_boost_norm_cap,
            min_term_len_for_phrase_match=lexicon_min_term_len_for_phrase_match,
            strict=strict_lexicon,
            verbose=True,
        )

        # path
        self.data_path = data_path
        self.raw_path = osp.join(data_path, 'raw')

    def __len__(self):
        return len(os.listdir(self.raw_path))

    def _get_enhanced_embedding(self, text, role):
        base_x = get_word2vec_embedding(self.word2vec, text)
        enhanced_x = self.taskrumor_lexicon.enhance_embedding(
            text=text,
            base_embedding=base_x,
            word2vec=self.word2vec,
            role=role,
        )
        return enhanced_x

    def __iter__(self):
        file_list = os.listdir(self.raw_path)
        random.shuffle(file_list)
        for i, file_name in enumerate(file_list):
            if not file_name.endswith('.json'):
                continue
            file_path = osp.join(self.raw_path, file_name)
            post = json.load(open(file_path, 'r', encoding='utf-8'))
            one_data = {'label': post['source']['label']} if 'label' in post['source'].keys() else {}
            chain_identifier_list = []
            depth_list = []
            type_list = []
            level1_index = []

            # process source
            x = self._get_enhanced_embedding(post['source'][self.content_key], role='source')
            chain_identifier_list.append(post['source']['chain identifier'])
            depth_list.append(post['source']['depth'])
            type_list.append(post['source']['type'])
            level1_index.append(0)

            # process deep conversation
            deep_conversations = post['comment']['deep conversation']
            for chain in deep_conversations:
                if chain['chain identifier'] > self.max_chain_identifier - 1 or len(
                        chain_identifier_list) > self.max_sequence_length:
                    break
                level1_index.append(len(chain_identifier_list))
                for comment in chain['comments'][:40]:
                    c_x = self._get_enhanced_embedding(comment[self.content_key], role='comment')
                    x = torch.cat((x, c_x), dim=0)
                    chain_identifier_list.append(chain['chain identifier'])
                    depth_list.append(comment['depth'])
                    type_list.append(chain['type'])

            # process shallow conversation
            shallow_conversations = post['comment']['shallow conversation']
            for comment in shallow_conversations:
                if comment['chain identifier'] > self.max_chain_identifier - 1 or len(
                        chain_identifier_list) > self.max_sequence_length:
                    break
                level1_index.append(len(chain_identifier_list))
                c_x = self._get_enhanced_embedding(comment[self.content_key], role='comment')
                x = torch.cat((x, c_x), dim=0)
                chain_identifier_list.append(comment['chain identifier'])
                depth_list.append(comment['depth'])
                type_list.append(comment['type'])

            if self.use_chain_identifier:
                x = x + self.chain_identifier_matrix[torch.tensor(chain_identifier_list)]
            if self.use_depth_embedding:
                x = x + self.depth_embedding_matrix[torch.tensor(depth_list)]
            if self.use_type_embedding:
                x = x + self.type_embedding_matrix[torch.tensor(type_list)]

            one_data['x'] = x
            one_data['level1_index'] = torch.tensor(level1_index)
            one_data['pooling_index'] = torch.tensor(chain_identifier_list)
            yield one_data


def normalize(vector):
    mean = torch.mean(vector)
    std = torch.std(vector)
    normalized_vector = (vector - mean) / std
    return normalized_vector
