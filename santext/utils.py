from args import *
import logging
import torch
import json
import numpy as np
import re
import unicodedata
from tqdm import tqdm, trange
import string
from multiprocessing import Pool, cpu_count
from spacy.lang.en import English
import random
from scipy.special import softmax
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances, manhattan_distances
from collections import Counter

parser = get_parser()
args = parser.parse_args()



def SanText_plus_init(prob_matrix_init, word2id_init, sword2id_init, all_words_init, p_init, tokenizer_init):
    global prob_matrix
    global word2id
    global sword2id
    global id2sword
    global all_words
    global p
    global tokenizer

    prob_matrix = prob_matrix_init
    word2id = word2id_init
    sword2id = sword2id_init

    id2sword = {v: k for k, v in sword2id.items()}

    all_words = all_words_init
    p = p_init
    tokenizer = tokenizer_init


def SanText_plus(doc):
    new_doc = []
    for word in doc:
        if word in word2id:
            # In-vocab
            if word in sword2id:
                # Sensitive Words
                index = word2id[word]
                sampling_prob = prob_matrix[index]
                sampling_index = np.random.choice(len(sampling_prob), 1, p=sampling_prob)
                new_doc.append(id2sword[sampling_index[0]])
            else:
                # Non-sensitive words
                flip_p = random.random()
                if flip_p <= p:
                    # sample a word from Vs based on prob matrix
                    index = word2id[word]
                    sampling_prob = prob_matrix[index]
                    sampling_index = np.random.choice(len(sampling_prob), 1, p=sampling_prob)
                    new_doc.append(id2sword[sampling_index[0]])
                else:
                    # keep as the original
                    new_doc.append(word)
        else:
            # Out-of-Vocab words
            sampling_prob = 1 / len(all_words) * np.ones(len(all_words), )
            sampling_index = np.random.choice(len(sampling_prob), 1, p=sampling_prob)
            new_doc.append(all_words[sampling_index[0]])

    new_doc = " ".join(new_doc)
    return new_doc


def cal_probability(word_embed_1, word_embed_2, epsilon=2.0):
    distance = euclidean_distances(word_embed_1, word_embed_2)
    sim_matrix = -distance
    prob_matrix = softmax(epsilon * sim_matrix / 2, axis=1)
    return prob_matrix


def count_sentence_tokens(sentence):
    if args.embedding_type == "glove":
        tokenizer = English()
    vocab = Counter()
    tokenized_text = [token.text for token in tokenizer(sentence)]

    for token in tokenized_text:
        vocab[token] += 1

    return vocab


def word_normalize(text):
    """Resolve different type of unicode encodings."""
    return unicodedata.normalize('NFD', text)


def generate_new_sentence(sentence: str, contents) -> str:
    if args.method == "SanText":
        args.sensitive_word_percentage = 1.0
    tokenizer = English()
    vocab = count_sentence_tokens(sentence)

    sensitive_word_count = int(args.sensitive_word_percentage * len(vocab))
    words = [key for key, _ in vocab.most_common()]
    sensitive_words = words[-sensitive_word_count - 1:]

    sensitive_words2id = {word: k for k, word in enumerate(sensitive_words)}

    sensitive_word_embed = []
    all_word_embed = []

    word2id = {}
    sword2id = {}
    sensitive_count = 0
    all_count = 0
    # if args.embedding_type == "glove":
    #     num_lines = sum(1 for _ in open(args.word_embedding_path))
    #     logging.info("Loading Word Embedding File: %s" % args.word_embedding_path)
    #
    #     with open(args.word_embedding_path) as f:
    #         # Skip first line if of form count/dim.
    #         line = f.readline().rstrip().split(' ')
    #         if len(line) != 2:
    #             f.seek(0)
    #         for row in tqdm(f, total=num_lines - 1):
    #             content = row.rstrip().split(' ')
    #             cur_word = word_normalize(content[0])
    #             if cur_word in vocab and cur_word not in word2id:
    #                 word2id[cur_word] = all_count
    #                 all_count += 1
    #                 emb = [float(i) for i in content[1:]]
    #                 all_word_embed.append(emb)
    #                 if cur_word in sensitive_words2id:
    #                     sword2id[cur_word] = sensitive_count
    #                     sensitive_count += 1
    #                     sensitive_word_embed.append(emb)
    #             assert len(word2id) == len(all_word_embed)
    #             assert len(sword2id) == len(sensitive_word_embed)
    #         f.close()
    for word in vocab:
        if word not in word2id and word in contents:
            word2id[word] = all_count
            all_count += 1
            emb = contents[word]
            all_word_embed.append(emb)
            if word in sensitive_words2id:
                sword2id[word] = sensitive_count
                sensitive_count += 1
                sensitive_word_embed.append(emb)
        assert len(word2id) == len(all_word_embed)
        assert len(sword2id) == len(sensitive_word_embed)

    all_word_embed = np.array(all_word_embed, dtype='f')
    sensitive_word_embed = np.array(sensitive_word_embed, dtype='f')

    prob_matrix = cal_probability(all_word_embed, sensitive_word_embed, args.eps)

    doc = [token.text for token in tokenizer(sentence)]

    SanText_plus_init(prob_matrix, word2id, sword2id, words, args.p, tokenizer)

    new_sentence = SanText_plus(doc)

    return new_sentence
