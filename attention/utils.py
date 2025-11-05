import os
import random
import pandas as pd
import tiktoken
from sklearn.metrics.pairwise import euclidean_distances

import torch
from datasets import load_dataset
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm, trange
from collections import Counter, defaultdict
import json
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import numpy as np
import json
import random
import warnings
from args import *

import datetime

warnings.filterwarnings('ignore')

parser = get_parser()
args = parser.parse_args()

from global_config import (
    model, tokenizer, vocab, all_vocab_words,
    punct, stop_words,device
)


def compute_attention_weights(sentence: str, target_idx: int):
    word_list = sentence.split()
    target_word = word_list[target_idx]

    inputs = tokenizer(sentence, return_tensors='pt', add_special_tokens=True).to(device)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    def get_subword_positions(tokens, target_word):
        target_subwords = tokenizer.tokenize(target_word)
        subword_len = len(target_subwords)
        for i in range(len(tokens) - subword_len + 1):
            if tokens[i:i + subword_len] == target_subwords:
                return (i, i + subword_len - 1)
        raise ValueError(f"目标词 {target_word} 的子词未找到")

    start_pos, end_pos = get_subword_positions(tokens, target_word)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    hidden_states = outputs.last_hidden_state.squeeze(0)
    attentions = outputs.attentions[-1].squeeze(0)
    avg_attn = attentions.mean(dim=0)
    target_subword_attn = avg_attn[start_pos:end_pos + 1]
    avg_subword_attn = target_subword_attn.mean(dim=0)
    alpha = F.softmax(avg_subword_attn, dim=0)

    return alpha, hidden_states


def compute_contextual_embedding(sentence: str, target_idx: int) -> torch.Tensor:
    alpha, hidden_states = compute_attention_weights(sentence, target_idx)
    return torch.matmul(alpha, hidden_states)


def contextual_similarity(sentence: str, target_idx: int, candidate_word: str, target_ce) -> float:
    word_list = sentence.split()
    perturbed_word_list = word_list.copy()
    perturbed_word_list[target_idx] = candidate_word
    perturbed_sentence = " ".join(perturbed_word_list)
    ce_y = compute_contextual_embedding(perturbed_sentence, target_idx)

    return F.cosine_similarity(target_ce, ce_y, dim=0).item()


def embed_similarity(x: str, y: str) -> float:
    if x not in vocab or y not in vocab:
        return 0.0
    embed_x = vocab[x]
    embed_y = vocab[y]
    euclid_dist = torch.norm(embed_x - embed_y, p=2).item()
    return 1.0 / (1.0 + euclid_dist)


def utility_function(sentence: str, target_idx: int, x: str, y: str, alpha_t: float = 0.5, target_ce=None):
    s_emb = embed_similarity(x, y)
    s_ctx = contextual_similarity(sentence, target_idx, y, target_ce)
    return alpha_t * s_emb + (1 - alpha_t) * s_ctx


def sample_candidate_by_exponential_mechanism(sentence: str, target_idx: int, alpha_t: float = 0.5,
                                              epsilon: float = 1.0) -> str:
    x = sentence.split()[target_idx]
    if x not in vocab:
        return x

    ce_x = compute_contextual_embedding(sentence, target_idx)
    utility_scores = {}
    for y in all_vocab_words:
        utility_scores[y] = utility_function(sentence, target_idx, x, y, alpha_t, ce_x)

    unnormalized_probs = [np.exp((epsilon * utility_scores[y]) / 2) for y in all_vocab_words]
    total = sum(unnormalized_probs)
    probs = [p / total for p in unnormalized_probs]

    sampled_word = np.random.choice(all_vocab_words, p=probs)
    return sampled_word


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


def generate_perturbed_sentence(
        original_sentence: str,
        alpha_t: float = 0.5,
        epsilon: float = 1.0,
        query_table: dict = None
):
    word_list = original_sentence.split()
    perturbed_word_list = word_list.copy()

    for target_idx in range(len(word_list)):

        if is_number(word_list[target_idx]):
            perturbed_word_list[target_idx] = word_list[target_idx]
            continue
        if len(word_list[target_idx]) == 1 and word_list[target_idx].isalpha():
            perturbed_word_list[target_idx] = word_list[target_idx]
            continue
        if (word_list[target_idx] in punct) or (word_list[target_idx] in stop_words):
            perturbed_word_list[target_idx] = word_list[target_idx]
            continue
        if word_list[target_idx] in query_table:
            perturbed_word_list[target_idx] = query_table[word_list[target_idx]]
            continue

        sampled_word = sample_candidate_by_exponential_mechanism(
            original_sentence, target_idx, alpha_t, epsilon
        )
        perturbed_word_list[target_idx] = str(sampled_word)
        query_table[word_list[target_idx]] = str(sampled_word)

    return " ".join(perturbed_word_list), query_table
