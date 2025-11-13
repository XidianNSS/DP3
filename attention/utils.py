import torch
import torch.nn.functional as F
import numpy as np
import warnings
from args import *
import random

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
        hidden_states = outputs.last_hidden_state.squeeze(0)
        attentions = outputs.attentions[-1].squeeze(0)
        avg_attn = attentions.mean(dim=0)
        target_subword_attn = avg_attn[start_pos:end_pos + 1]
        avg_subword_attn = target_subword_attn.mean(dim=0)
        alpha = F.softmax(avg_subword_attn, dim=0)

        return alpha, hidden_states
    else:
        sentence_word_list = sentence.split()
        target_word = sentence_word_list[target_idx]

        combined_sentence = f"{sentence2} {tokenizer.sep_token} {sentence}"
        inputs = tokenizer(combined_sentence, return_tensors='pt', add_special_tokens=True).to(device)
        combined_tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])  # 拼接后的完整子词序列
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
            raise ValueError(f"目标词 {target_word} 在拼接序列中未找到子词（拼接序列：{combined_tokens}）")

        start_pos, end_pos = get_subword_positions_in_combined(target_word, sentence2)

        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        hidden_states = outputs.last_hidden_state.squeeze(0)
        attentions = outputs.attentions[-1].squeeze(0)
        avg_attn = attentions.mean(dim=0)
        target_subword_attn = avg_attn[start_pos:end_pos + 1]
        avg_subword_attn = target_subword_attn.mean(dim=0)
        alpha = F.softmax(avg_subword_attn, dim=0)

        return alpha, hidden_states


def compute_contextual_embedding(sentence: str, target_idx: int, history_sentence) -> torch.Tensor:
    alpha, hidden_states = compute_attention_weights(sentence, target_idx, history_sentence)
    return torch.matmul(alpha, hidden_states)


def contextual_similarity(sentence: str, target_idx: int, candidate_word: str, target_ce, sentence2: str) -> float:
    word_list = sentence.split()
    perturbed_word_list = word_list.copy()
    perturbed_word_list[target_idx] = candidate_word
    perturbed_sentence = " ".join(perturbed_word_list)

    ce_y = compute_contextual_embedding(perturbed_sentence, target_idx, sentence2)

    return F.cosine_similarity(target_ce, ce_y, dim=0).item()


def embed_similarity(x: str, y: str) -> float:
    if x not in vocab or y not in vocab:
        return 0.0
    embed_x = vocab[x]
    embed_y = vocab[y]
    euclid_dist = torch.norm(embed_x - embed_y, p=2).item()
    return 1.0 / (1.0 + euclid_dist)


def utility_function(sentence: str, target_idx: int, x: str, y: str, alpha_t: float = 0.5, history_sentence: str = "",
                     target_ce=None):
    s_emb = embed_similarity(x, y)
    s_ctx = contextual_similarity(sentence, target_idx, y, target_ce, history_sentence)
    return alpha_t * s_emb + (1 - alpha_t) * s_ctx


def bucket_sampling(utility_scores, epsilon, num_buckets):
    # Step 1: 提取效用值与候选项

    tokens = list(utility_scores.keys())
    utilities = np.array(list(utility_scores.values()), dtype=float)

    u_min, u_max = np.min(utilities), np.max(utilities)

    # Step 2: 均匀划分效用区间
    bucket_edges = np.linspace(u_min, u_max, num_buckets + 1)
    buckets = [[] for _ in range(num_buckets)]

    for token, u in zip(tokens, utilities):
        # 找到所属桶
        idx = np.searchsorted(bucket_edges, u, side='right') - 1
        idx = min(idx, num_buckets - 1)
        buckets[idx].append((token, u))

    # Step 3: 计算每个桶的总权重（指数机制分布）
    bucket_weights = []
    # for i, bucket in enumerate(buckets):
    #     if len(bucket) == 0:
    #         bucket_weights.append(0)
    #         continue
    #     scores = np.array([u for _, u in bucket])
    #     weights = np.exp((epsilon * scores) / (2 * 1))
    #     bucket_weights.append(np.sum(weights))

    for bucket in buckets:
        if len(bucket) == 0:
            bucket_weights.append(0)
            continue
        avg_score = np.mean([u for _, u in bucket])
        # 以平均效用计算桶的指数权重
        bucket_weight = np.exp((epsilon * avg_score) / 2)
        bucket_weights.append(bucket_weight)

    bucket_weights = np.array(bucket_weights, dtype=float)
    if np.sum(bucket_weights) == 0:
        raise ValueError("所有桶的权重为0，检查效用值范围或参数设置。")

    # Step 4: 按桶权重抽样桶
    bucket_probs = bucket_weights / np.sum(bucket_weights)
    chosen_bucket_idx = np.random.choice(np.arange(num_buckets), p=bucket_probs)
    chosen_bucket = buckets[chosen_bucket_idx]

    # Step 5: 在选定的桶内再次按指数机制抽样
    tokens_in_bucket = [t for t, _ in chosen_bucket]
    scores_in_bucket = np.array([u for _, u in chosen_bucket])
    weights_in_bucket = np.exp((epsilon * scores_in_bucket) / 2)
    probs_in_bucket = weights_in_bucket / np.sum(weights_in_bucket)

    chosen_token = np.random.choice(tokens_in_bucket, p=probs_in_bucket)

    return chosen_token


def sample_candidate_by_exponential_mechanism(sentence: str, target_idx: int, history_sentence: str,
                                              alpha_t: float = 0.5, epsilon: float = 1.0) -> str:
    x = sentence.split()[target_idx]
    if x not in vocab:
        return x

    ce_x = compute_contextual_embedding(sentence, target_idx, history_sentence)
    utility_scores = {}
    for y in all_vocab_words:
        utility_scores[y] = utility_function(sentence, target_idx, x, y, alpha_t, history_sentence, ce_x)

    # 候选top_5结果查看
    # sorted_utility = sorted(utility_scores.items(), key=lambda item: item[1], reverse=True)
    # top_5 = sorted_utility[:5]
    # print(f"{x}: {top_5}")
    # print("\n")

    # unnormalized_probs = [np.exp((epsilon * utility_scores[y]) / 2) for y in all_vocab_words]
    # total = sum(unnormalized_probs)
    # probs = [p / total for p in unnormalized_probs]
    #
    # word_to_prob = dict(zip(all_vocab_words, probs))
    # top5_with_probs = []
    # for word, score in top_5:
    #     norm_prob = word_to_prob[word]  # 对应词的归一化概率
    #     top5_with_probs.append((word, norm_prob))
    # print(f"{x}经过指数机制和归一化后概率为：{top5_with_probs}")
    #
    # sampled_word = np.random.choice(all_vocab_words, p=probs)
    sampled_word = bucket_sampling(utility_scores, args.eps, args.num_buckets)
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
            original_sentence, target_idx, history_sentence, alpha_t, epsilon
        )
        perturbed_word_list[target_idx] = str(sampled_word)
        query_table[word_list[target_idx]] = str(sampled_word)

    return " ".join(perturbed_word_list), query_table
