from args import *

import torch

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
    try:
        rouge_l_f1 = attacker.evaluate_attack(original_text, predicted_text)
        return rouge_l_f1
    except Exception as e:
        print(e)
        return None


def knn_attack_dict(token_map):
    valid_token_pairs = []
    for origin_word, sub_word in token_map:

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

    for i in range(0, len(valid_token_pairs), batch_size):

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

    return all_token, attack_token
