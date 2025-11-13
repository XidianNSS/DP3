import os
import random
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm, trange
from collections import Counter, defaultdict
import json
import string
import nltk
# from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import torch.nn.functional as F
import re
from scipy.spatial.distance import cosine
from torch.nn.functional import cosine_similarity

import warnings
from args import *
from transformers import BertTokenizer, BertForSequenceClassification, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer, \
    AutoModel
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

import datetime
import logging
from datasets import load_dataset
import torch
from transformers import BertTokenizer, BertForMaskedLM
from global_config import (
    attacker, punct, stop_words,
    embeddings_tensor, idx2word, word2idx
)

parser = get_parser()
args = parser.parse_args()


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        pass
    try:
        import unicodedata
        unicodedata.numeric(s)
        return True
    except (TypeError, ValueError):
        pass
    return False


def bert_embedding_attack(origin_sentence, sub_sentence):
    perturbed_text = sub_sentence
    origin_text = origin_sentence

    predicted_text, original_text, attack_rate = attacker.run_attack(origin_text, perturbed_text)
    rouge_l_f1 = attacker.evaluate_attack(original_text, predicted_text)

    return rouge_l_f1


def knn_attack_dict(token_map):
    valid_token_pairs = []
    for origin_word, sub_word in token_map.items():

        if (sub_word in punct or sub_word in stop_words or is_number(sub_word)):
            continue
        if (origin_word in punct or origin_word in stop_words or is_number(origin_word)):
            continue
        if sub_word not in word2idx:
            continue
        valid_token_pairs.append((origin_word, sub_word))

    if not valid_token_pairs:
        print("没有有效token对可评估")
        return 0, 0

    batch_size = 16
    all_token = 0
    attack_token = 0

    for i in trange(0, len(valid_token_pairs), batch_size, desc="KNN攻击评估"):
        # 取当前批次的token对
        batch_pairs = valid_token_pairs[i:i + batch_size]
        origin_words_batch, sub_words_batch = zip(*batch_pairs)

        sub_word_indices = [word2idx[w] for w in sub_words_batch]
        query_vectors = embeddings_tensor[sub_word_indices]

        dist = torch.cdist(query_vectors, embeddings_tensor, p=2)

        top_indices = dist.argsort(dim=1)[:, :args.attack_top_k].cpu().numpy()

        for j, (origin_word, sub_word) in enumerate(batch_pairs):
            neighbors = [idx2word[idx] for idx in top_indices[j] if idx < len(idx2word)]
            if origin_word in neighbors:
                attack_token += 1
            all_token += 1

    if all_token > 0:
        print(f"攻击成功率：{attack_token / all_token:.4f}")
    return all_token, attack_token
