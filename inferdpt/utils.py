import os
import random
import pandas as pd
import numpy as np
import tiktoken
from sklearn.metrics.pairwise import euclidean_distances

import torch
from datasets import load_dataset
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm, trange
from collections import Counter, defaultdict
import json
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

import warnings
from args import *
from transformers import BertTokenizer, BertForSequenceClassification
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler

import datetime

warnings.filterwarnings('ignore')

parser = get_parser()
args = parser.parse_args()


def calculate_distance(i, j, vector_matrix, pb):
    distance = euclidean_distances(vector_matrix[i].reshape(1, -1).astype(np.longdouble),
                                   vector_matrix[j].reshape(1, -1).astype(np.longdouble))
    pb.update(1)
    return i, j, distance[0, 0]


def load_local_stopwords(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return set([line.strip() for line in f if line.strip()])


def generate_tasks(n_vectors):
    for i in range(n_vectors):
        for j in range(i + 1, n_vectors):
            # 逐一生成结果，而非一次性返回所有结果
            yield (i, j)


def add_laplace_noise_to_vector(vector, epsilon, delta_f_new):
    vector = np.asarray(vector, dtype=np.longdouble)

    tt = 0
    if (epsilon * 19.064721649556482 - 38.1294334077209) > 0:
        tt = 0.01658160142016071 * np.log(epsilon * 19.064721649556482 - 38.1294334077209) + 9.311083811697406
    if epsilon < 2:
        beta_values = delta_f_new / epsilon
    else:
        beta_values = delta_f_new / tt
    beta_values = beta_values.astype(np.longdouble)
    noisy_vector = np.zeros_like(vector, dtype=np.longdouble)
    for dim in range(len(vector)):
        noise = np.random.laplace(0, beta_values[dim])
        noisy_vector[dim] = vector[dim] + noise
    return noisy_vector.astype(float)


def create_vocab_candidates(delta_f_new=None):
    if not os.path.exists(f'./inferdpt/data/sorted_cl100_embeddings.json'):
        with open("./embeddings/cl100_embeddings.json", 'r') as f:
            data_t = json.load(f)
            data = {k: data_t[k] for k in list(data_t.keys())}
            data_t = None
        word_list = list(data.keys())
        vector_matrix = np.array(list(data.values()))
        data = None
        n_vectors = len(word_list)
        distance_matrix = np.zeros((n_vectors, n_vectors))
        total_tasks = (n_vectors * (n_vectors - 1)) // 2
        results = [None] * total_tasks
        if not os.path.exists(f'./inferdpt/data/temp_distance_json_path.json'):
            with tqdm(total=int(n_vectors * (n_vectors - 1) / 2)) as pb:
                pb.set_description('Inference process')
                tasks = list(generate_tasks(n_vectors))
                for index, task in enumerate(tasks):
                    try:
                        results[index] = calculate_distance(task[0], task[1], vector_matrix, pb)
                    except Exception as e:
                        print(f"Task at index {index} failed with exception {e}")
                for i, j, distance in results:
                    # 矩阵填充
                    distance_matrix[i, j] = distance
                    distance_matrix[j, i] = distance
            temp_distance_matrix = distance_matrix
            temp_distance_dict_matrix = {}
            for i, word1 in enumerate(word_list):
                for j, word2 in enumerate(word_list):
                    pair = tuple(sorted([word1, word2]))
                    if pair in temp_distance_dict_matrix:
                        continue
                    temp_distance_dict_matrix[str(pair)] = float(temp_distance_matrix[i, j])
            with open('./inferdpt/data/temp_distance_json_path.json', 'w') as f:
                json.dump(temp_distance_dict_matrix, f)
        if os.path.exists(f'./inferdpt/data/temp_distance_json_path.json'):
            with open('./inferdpt/data/temp_distance_json_path.json', 'r') as f:
                temp_distance_dict_matrix = json.load(f)
            word_to_index = {}
            # 设置进度条
            with tqdm(total=len(word_list)) as pbwi:
                pbwi.set_description('word_to_index process')
                for idx, word in enumerate(word_list):
                    word_to_index[word] = idx
                    # 进度条更新
                    pbwi.update(1)
            n = len(word_list)
            temp_distance_matrix = np.zeros((n, n))
            with tqdm(total=len(temp_distance_dict_matrix)) as pbm:
                pbm.set_description('')
                for key, value in temp_distance_dict_matrix.items():
                    word1, word2 = tuple(key.strip("()").split(", "))
                    i = word_to_index[word1.strip("'")]
                    j = word_to_index[word2.strip("'")]
                    temp_distance_matrix[i, j] = value
                    temp_distance_matrix[j, i] = value
                    pbm.update(1)
            sorted_distance_dict_matrix = {}
            with tqdm(total=n) as pbm:
                pbm.set_description('Sorted process')
                for i, word in enumerate(word_list):
                    sorted_indices = np.argsort(temp_distance_matrix[i])
                    sorted_words = [(word_list[j], temp_distance_matrix[i, j]) for j in sorted_indices]
                    sorted_distance_dict_matrix[word] = sorted_words
                    pbm.update(1)

        with open('./inferdpt/data/sorted_cl100_embeddings.json', 'w') as f:
            json.dump(sorted_distance_dict_matrix, f)
    if not os.path.exists(f'./inferdpt/data/sensitivity_of_embeddings.json'):
        json_path = "./embeddings/cl100_embeddings.json"
        with open(json_path, 'r') as f:
            vector_data_json = json.load(f)
        word_list = list(vector_data_json.keys())
        vector_matrix = np.array(list(vector_data_json.values()))
        n_dimensions = vector_matrix.shape[1]
        delta_f_new = np.zeros(n_dimensions)
        for dim in trange(n_dimensions):
            dim_data = vector_matrix[:, dim]
            sorted_dim_data = np.sort(dim_data)
            differences = sorted_dim_data[-1] - sorted_dim_data[0]
            delta_f_new[dim] = differences
        delta_f_new_json_path = './inferdpt/data/sensitivity_of_embeddings.json'
        with open(delta_f_new_json_path, 'w') as f:
            # tolist()转为原生python列表格式，直接对值进行转换
            json.dump(delta_f_new.tolist(), f)
    else:
        if delta_f_new is None:
            with open('./inferdpt/data/sensitivity_of_embeddings.json', 'r') as f:
                delta_f_new = np.array(json.load(f))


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


def perturb_sentence(sentence, epsilon, token_to_vector_dict, sorted_distance_data, delta_f_new, query_list):
    enc = tiktoken.encoding_for_model('gpt-4')
    tokens_b = enc.encode(sentence)
    tokens = [(enc.decode_single_token_bytes(t)).decode('Latin-1') for t in tokens_b]
    new_tokens = []
    Delta_u = 1.0
    exp_factor = epsilon / (2 * Delta_u)

    for origin_token in tokens:
        # 处理空格前缀（保持原逻辑）
        if origin_token[0] == ' ':
            processed_token = origin_token[1:]
        else:
            processed_token = origin_token

        # 处理数字（保持原逻辑）
        if is_number(origin_token):
            new_tokens.append(origin_token)
            continue

        if len(origin_token) == 1 or origin_token.isalpha():
            new_tokens.append(origin_token)
            continue

        # 获取词向量（保持原逻辑）
        origin_embed = token_to_vector_dict.get(processed_token, None)
        if origin_embed is None:
            new_tokens.append(origin_token)
            continue

        # 添加拉普拉斯噪声（保持原逻辑）
        noise_embed = add_laplace_noise_to_vector(origin_embed, epsilon, delta_f_new)
        distance = np.linalg.norm(origin_embed - noise_embed)

        # 查找近义词（保持原逻辑）
        sorted_distances = sorted_distance_data.get(processed_token, None)
        if sorted_distances is None:
            new_tokens.append(origin_token)
            continue

        # 筛选候选词（保持原逻辑）
        distances_only = np.array([item[1] for item in sorted_distances])
        index = np.searchsorted(distances_only, distance)
        close_tokens = [item[0] for item in sorted_distances[:index]]
        close_distances = np.array([item[1] for item in sorted_distances[:index]])

        if not close_tokens:
            new_tokens.append(origin_token)
            continue

        # 基于指数机制选择替换词（保持原逻辑）
        unnormalized_probs = np.exp(exp_factor * ((distance - close_distances) / distance))
        probs = unnormalized_probs / np.sum(unnormalized_probs)
        selected_token = np.random.choice(close_tokens, p=probs)

        # 恢复空格前缀（保持原逻辑）
        if origin_token[0] == ' ':
            new_tokens.append(' ' + selected_token)
            query_list.append((processed_token, str(selected_token)))
        else:
            new_tokens.append(selected_token)
            query_list.append((processed_token, str(selected_token)))

    return ' '.join(new_tokens), query_list


def add_laplace_noise_to_vector2(vector, epsilon, delta_f_new=None):
    vector = np.asarray(vector, dtype=np.float32)
    try:
        with open('./data/sensitivity_of_embeddings.json', 'r') as f:
            delta_f_new = np.array(json.load(f))
    except Exception as e:
        print(e)
    tt = 0
    if (epsilon * 19.064721649556482 - 38.1294334077209) > 0:
        tt = 0.01658160142016071 * np.log(epsilon * 19.064721649556482 - 38.1294334077209) + 9.311083811697406
    if epsilon < 2:
        beta_values = delta_f_new / epsilon
    else:
        beta_values = delta_f_new / tt
    beta_values = beta_values.astype(np.float32)
    noisy_vector = np.zeros_like(vector, dtype=np.float32)
    for dim in range(len(vector)):
        noise = np.random.laplace(0, beta_values[dim])
        noisy_vector[dim] = vector[dim] + noise
    return noisy_vector.astype(float)


def create_candidates_file():
    test_data = load_dataset(path="parquet", data_dir="./datasets/SST2")["validation"]
    test_df = test_data.to_pandas()
    test_corpus = " ".join(test_df.sentence)
    test_corpus2 = " ".join(test_df.question)
    corpus = test_corpus + " " + test_corpus2

    word_freq1 = [x[0] for x in Counter(corpus.split()).most_common()]

    if not os.path.exists(f'./inferdpt/data/sorted_cl100_embeddings.json'):

        word_freq = []
        emb = []
        word_list = []
        embeddings = []
        with open(f'./embeddings/glove.840B.300d.txt', 'r', encoding='utf-8') as file:
            for line in file:
                parts = line.strip().split(" ")
                if len(parts) < 301:  # 至少需要1个单词+300个数值
                    continue
                word = parts[0]
                try:
                    vector = list(map(float, parts[1:]))
                except Exception as e:
                    print(f"Error loading vector for {word}: {e}")
                    continue

                embeddings.append(vector)
                word_list.append(word)

        for i in tqdm(range(len(word_freq1))):
            if word_freq1[i] in word_list:
                emb.append(embeddings[i])
                word_freq.append(word_freq1[i])

        vector_matrix = np.array(emb, dtype=np.float32)
        n_vectors = len(word_freq)
        distance_matrix = np.zeros((n_vectors, n_vectors), dtype=np.float32)
        total_tasks = (n_vectors * (n_vectors - 1)) // 2
        results = [None] * total_tasks
        if not os.path.exists(f'./inferdpt/data/temp_distance_json_path.json'):
            with tqdm(total=int(n_vectors * (n_vectors - 1) / 2)) as pb:
                pb.set_description('Inference process')
                tasks = list(generate_tasks(n_vectors))
                for index, task in enumerate(tasks):
                    try:
                        results[index] = calculate_distance(task[0], task[1], vector_matrix, pb)
                    except Exception as e:
                        print(f"Task at index {index} failed with exception {e}")
                for i, j, distance in results:
                    # 矩阵填充
                    distance_matrix[i, j] = distance
                    distance_matrix[j, i] = distance
            temp_distance_matrix = distance_matrix
            temp_distance_dict_matrix = {}
            for i, word1 in enumerate(word_freq):
                for j, word2 in enumerate(word_freq):
                    pair = tuple(sorted([word1, word2]))
                    if pair in temp_distance_dict_matrix:
                        continue
                    temp_distance_dict_matrix[str(pair)] = float(temp_distance_matrix[i, j])
            with open('./inferdpt/data/temp_distance_json_path.json', 'w') as f:
                json.dump(temp_distance_dict_matrix, f)
        if os.path.exists(f'./inferdpt/data/temp_distance_json_path.json'):
            with open('./inferdpt/data/temp_distance_json_path.json', 'r') as f:
                temp_distance_dict_matrix = json.load(f)
            word_to_index = {}
            # 设置进度条
            word_freq2 = [s.strip() for s in word_freq if s and s.strip()]
            with tqdm(total=len(word_freq2)) as pbwi:
                pbwi.set_description('word_to_index process')
                for idx, word in enumerate(word_freq2):
                    word_to_index[word] = idx
                    # 进度条更新
                    pbwi.update(1)
            n = len(word_to_index)
            temp_distance_matrix = np.zeros((n, n))
            with tqdm(total=len(temp_distance_dict_matrix)) as pbm:
                pbm.set_description('')
                for key, value in temp_distance_dict_matrix.items():
                    word1, word2 = tuple(key.strip("()").split(", "))
                    clean_word1 = word1.strip("'\"")  # 同时移除单引号和双引号
                    clean_word2 = word2.strip("'\"")

                    if not clean_word1:
                        continue
                    if not clean_word2:
                        continue

                    i = word_to_index[clean_word1]
                    j = word_to_index[clean_word2]
                    temp_distance_matrix[i, j] = value
                    temp_distance_matrix[j, i] = value
                    pbm.update(1)
            sorted_distance_dict_matrix = {}
            with tqdm(total=n) as pbm:
                pbm.set_description('Sorted process')
                for i, word in enumerate(word_freq2):
                    sorted_indices = np.argsort(temp_distance_matrix[i])
                    sorted_words = [(word_freq2[j], temp_distance_matrix[i, j]) for j in sorted_indices]
                    sorted_distance_dict_matrix[word] = sorted_words
                    pbm.update(1)

            with open('./inferdpt/data/sorted_cl100_embeddings.json', 'w') as f:
                json.dump(sorted_distance_dict_matrix, f)
    if not os.path.exists(f'./inferdpt/data/sensitivity_of_embeddings.json'):
        embeddings = []
        word_list = []
        with open(f'./embeddings/glove.840B.300d.txt', 'r', encoding='utf-8') as file:
            for line in file:
                parts = line.strip().split(" ")
                if len(parts) < 301:  # 至少需要1个单词+300个数值
                    continue
                word = parts[0]
                try:
                    vector = list(map(float, parts[1:]))
                except Exception as e:
                    print(f"Error loading vector for {word}: {e}")
                    continue

                embeddings.append(vector)
                word_list.append(word)

        vector_matrix = np.array(embeddings)
        n_dimensions = vector_matrix.shape[1]
        delta_f_new = np.zeros(n_dimensions)
        for dim in trange(n_dimensions):
            dim_data = vector_matrix[:, dim]
            sorted_dim_data = np.sort(dim_data)
            differences = sorted_dim_data[-1] - sorted_dim_data[0]
            delta_f_new[dim] = differences
        delta_f_new_json_path = './inferdpt/data/sensitivity_of_embeddings.json'
        with open(delta_f_new_json_path, 'w') as f:
            # tolist()转为原生python列表格式，直接对值进行转换
            json.dump(delta_f_new.tolist(), f)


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
