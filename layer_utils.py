import torch
import torch.nn.functional as F
import numpy as np
import warnings
from args import *
import random
from tqdm import tqdm

from transformers import logging as hf_logging

hf_logging.set_verbosity_error()
warnings.filterwarnings('ignore')

parser = get_parser()
args = parser.parse_args()

from global_config import (
    model, tokenizer, vocab, all_vocab_words,
    punct, stop_words, device
)


def compute_attention_weights(sentence: str, target_idx: int, sentence2: str):
    if not sentence2:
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
        hidden_states = outputs.last_hidden_state.squeeze(0)  # [seq_len, hidden_dim]
        attentions = outputs.attentions[-1].squeeze(0)  # [num_heads, seq_len, seq_len]

        # 计算注意力权重：先对head取平均，再取目标位置对所有位置的注意力
        avg_attn = attentions.mean(dim=0)  # [seq_len, seq_len]
        target_attn = avg_attn[start_pos:end_pos + 1].mean(dim=0)  # [seq_len]
        alpha = F.softmax(target_attn, dim=0)  # [seq_len]

        return alpha, hidden_states, inputs['attention_mask']
    else:
        sentence_word_list = sentence.split()
        target_word = sentence_word_list[target_idx]

        combined_sentence = f"{sentence2} {tokenizer.sep_token} {sentence}"
        inputs = tokenizer(combined_sentence, return_tensors='pt', add_special_tokens=True).to(device)
        combined_tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        cls_token = tokenizer.cls_token
        sep_token = tokenizer.sep_token

        def get_subword_positions_in_combined(target_word, sentence2):
            sentence2_subwords = tokenizer.tokenize(sentence2)
            sentence_start_idx = 1 + len(sentence2_subwords) + 1
            sentence_end_idx = len(combined_tokens) - 1
            sentence_subwords_in_combined = combined_tokens[sentence_start_idx:sentence_end_idx]

            target_subwords = tokenizer.tokenize(target_word)
            subword_len = len(target_subwords)
            for i in range(len(sentence_subwords_in_combined) - subword_len + 1):
                if sentence_subwords_in_combined[i:i + subword_len] == target_subwords:
                    start = sentence_start_idx + i
                    end = start + subword_len - 1
                    return (start, end)
            raise ValueError(f"目标词 {target_word} 在拼接序列中未找到子词")

        start_pos, end_pos = get_subword_positions_in_combined(target_word, sentence2)

        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        hidden_states = outputs.last_hidden_state.squeeze(0)  # [seq_len, hidden_dim]
        attentions = outputs.attentions[-1].squeeze(0)  # [num_heads, seq_len, seq_len]

        # 计算注意力权重：先对head取平均，再取目标位置对所有位置的注意力
        avg_attn = attentions.mean(dim=0)  # [seq_len, seq_len]
        target_attn = avg_attn[start_pos:end_pos + 1].mean(dim=0)  # [seq_len]
        alpha = F.softmax(target_attn, dim=0)  # [seq_len]

        return alpha, hidden_states, inputs['attention_mask']


def compute_contextual_embedding(sentence: str, target_idx: int, history_sentence) -> torch.Tensor:
    alpha, hidden_states, _ = compute_attention_weights(sentence, target_idx, history_sentence)
    # alpha: [seq_len], hidden_states: [seq_len, hidden_dim]
    contextual_emb = torch.matmul(alpha.unsqueeze(0), hidden_states).squeeze(0)  # [hidden_dim]
    return contextual_emb


def get_target_subword_positions(sentence: str, target_idx: int, history_sentence: str, candidate_word: str):
    """获取候选词在句子中的子词位置"""
    word_list = sentence.split()
    perturbed_word_list = word_list.copy()
    perturbed_word_list[target_idx] = candidate_word
    perturbed_sentence = " ".join(perturbed_word_list)

    if history_sentence:
        perturbed_sentence = f"{history_sentence} {tokenizer.sep_token} {perturbed_sentence}"

    inputs = tokenizer(perturbed_sentence, return_tensors='pt', add_special_tokens=True)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

    target_subwords = tokenizer.tokenize(candidate_word)
    subword_len = len(target_subwords)

    for i in range(len(tokens) - subword_len + 1):
        if tokens[i:i + subword_len] == target_subwords:
            return (i, i + subword_len - 1)

    raise ValueError(f"候选词 {candidate_word} 的子词未找到")


def compute_batch_contextual_embeddings(sentence: str, target_idx: int, candidate_words: list, history_sentence: str):
    """批量计算候选词的上下文嵌入"""
    word_list = sentence.split()
    perturbed_sentences = []

    # 生成所有扰动句子
    for y in candidate_words:
        perturbed_word_list = word_list.copy()
        perturbed_word_list[target_idx] = y
        perturbed_sentence = " ".join(perturbed_word_list)
        if history_sentence:
            perturbed_sentence = f"{history_sentence} {tokenizer.sep_token} {perturbed_sentence}"
        perturbed_sentences.append(perturbed_sentence)

    # 批量编码
    inputs = tokenizer(perturbed_sentences, return_tensors='pt', padding=True, truncation=True,
                       add_special_tokens=True).to(device)

    # 批量前向传播
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    batch_hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_dim]
    batch_attentions = outputs.attentions[-1]  # [batch_size, num_heads, seq_len, seq_len]
    batch_size = batch_hidden_states.shape[0]

    # 计算每个样本的上下文嵌入
    batch_ce = []
    for i in range(batch_size):
        # 获取当前样本的信息
        hidden_states = batch_hidden_states[i]  # [seq_len, hidden_dim]
        attentions = batch_attentions[i]  # [num_heads, seq_len, seq_len]

        # 获取当前候选词的子词位置
        candidate_word = candidate_words[i]
        try:
            start_pos, end_pos = get_target_subword_positions(sentence, target_idx, history_sentence, candidate_word)

            # 计算注意力权重
            avg_attn = attentions.mean(dim=0)  # [seq_len, seq_len]
            target_attn = avg_attn[start_pos:end_pos + 1].mean(dim=0)  # [seq_len]
            alpha = F.softmax(target_attn, dim=0)  # [seq_len]

            # 计算上下文嵌入：确保维度正确 [1, seq_len] × [seq_len, hidden_dim] = [1, hidden_dim]
            contextual_emb = torch.matmul(alpha.unsqueeze(0), hidden_states).squeeze(0)  # [hidden_dim]
            batch_ce.append(contextual_emb)

        except Exception as e:
            # 如果获取位置失败，使用CLS token的嵌入作为备选
            cls_emb = hidden_states[0]  # [hidden_dim]
            batch_ce.append(cls_emb)

    return torch.stack(batch_ce)  # [batch_size, hidden_dim]


def batch_contextual_similarity(sentence: str, target_idx: int, candidate_words: list, target_ce,
                                history_sentence: str) -> torch.Tensor:
    """批量计算上下文相似度"""
    batch_ce_y = compute_batch_contextual_embeddings(sentence, target_idx, candidate_words, history_sentence)
    # target_ce: [hidden_dim], batch_ce_y: [batch_size, hidden_dim]
    similarities = F.cosine_similarity(target_ce.unsqueeze(0), batch_ce_y, dim=1)  # [batch_size]
    return similarities


def batch_embed_similarity(x: str, y_list: list) -> torch.Tensor:
    """批量计算嵌入相似度"""
    if x not in vocab:
        return torch.zeros(len(y_list), device=device)

    embed_x = vocab[x]
    similarities = []
    for y in y_list:
        if y not in vocab:
            similarities.append(0.0)
        else:
            embed_y = vocab[y]
            euclid_dist = torch.norm(embed_x - embed_y, p=2)
            similarities.append(1.0 / (1.0 + euclid_dist))
    return torch.tensor(similarities, device=device)


def batch_utility_function(sentence: str, target_idx: int, x: str, y_list: list, alpha_t: float = 0.5,
                           history_sentence: str = "", target_ce=None) -> torch.Tensor:
    """批量计算效用函数"""
    s_emb = batch_embed_similarity(x, y_list)  # [batch_size]
    s_ctx = batch_contextual_similarity(sentence, target_idx, y_list, target_ce, history_sentence)  # [batch_size]
    utility = alpha_t * s_emb + (1 - alpha_t) * s_ctx  # [batch_size]
    return utility


def bucket_sampling(utility_scores, epsilon, num_buckets):
    tokens = list(utility_scores.keys())
    utilities = np.array(list(utility_scores.values()), dtype=float)

    u_min, u_max = np.min(utilities), np.max(utilities)
    bucket_edges = np.linspace(u_min, u_max, num_buckets + 1)
    buckets = [[] for _ in range(num_buckets)]

    for token, u in zip(tokens, utilities):
        idx = np.searchsorted(bucket_edges, u, side='right') - 1
        idx = min(idx, num_buckets - 1)
        buckets[idx].append((token, u))

    bucket_weights = []
    for bucket in buckets:
        if len(bucket) == 0:
            bucket_weights.append(0)
            continue
        avg_score = np.mean([u for _, u in bucket])
        bucket_weight = np.exp((epsilon * avg_score) / 2)
        bucket_weights.append(bucket_weight)

    bucket_weights = np.array(bucket_weights, dtype=float)
    if np.sum(bucket_weights) == 0:
        raise ValueError("所有桶的权重为0，检查效用值范围或参数设置。")

    bucket_probs = bucket_weights / np.sum(bucket_weights)
    chosen_bucket_idx = np.random.choice(np.arange(num_buckets), p=bucket_probs)
    chosen_bucket = buckets[chosen_bucket_idx]

    tokens_in_bucket = [t for t, _ in chosen_bucket]
    scores_in_bucket = np.array([u for _, u in chosen_bucket])
    weights_in_bucket = np.exp((epsilon * scores_in_bucket) / 2)
    probs_in_bucket = weights_in_bucket / np.sum(weights_in_bucket)

    chosen_token = np.random.choice(tokens_in_bucket, p=probs_in_bucket)
    return chosen_token


def sample_candidate_by_exponential_mechanism(sentence: str, target_idx: int, history_sentence: str,
                                              alpha_t: float = 0.5, epsilon: float = 1.0, batch_size: int = 128) -> str:
    x = sentence.split()[target_idx]
    if x not in vocab:
        return x

    ce_x = compute_contextual_embedding(sentence, target_idx, history_sentence)
    candidate_words = all_vocab_words
    utility_dict = {}

    # 分批处理候选词
    for i in range(0, len(candidate_words), batch_size):
        batch_candidates = candidate_words[i:i + batch_size]
        if not batch_candidates:
            continue

        # 计算当前批次的效用分数
        batch_utilities = batch_utility_function(
            sentence, target_idx, x, batch_candidates, alpha_t, history_sentence, ce_x
        )

        # 合并结果
        for word, score in zip(batch_candidates, batch_utilities):
            utility_dict[word] = score.item()

    # 桶抽样
    sampled_word = bucket_sampling(utility_dict, args.eps, args.num_buckets)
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
        history_sentence: str,
        alpha_t: float = 0.5,
        epsilon: float = 1.0,
        query_table: dict = None,
        temporary_table: dict = None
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
            temporary_table[word_list[target_idx]] = query_table[word_list[target_idx]]
            continue

        sampled_word = sample_candidate_by_exponential_mechanism(
            original_sentence, target_idx, history_sentence, alpha_t, epsilon
        )
        perturbed_word_list[target_idx] = str(sampled_word)
        query_table[word_list[target_idx]] = str(sampled_word)
        temporary_table[word_list[target_idx]] = str(sampled_word)

    return " ".join(perturbed_word_list), query_table, temporary_table
