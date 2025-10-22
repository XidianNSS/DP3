from args import *
import logging
import torch
import json
import numpy as np
import re
from tqdm import tqdm, trange
import string

parser = get_parser()
args = parser.parse_args()

logger = logging.getLogger(__name__)


def load_local_stopwords(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return set([line.strip() for line in f if line.strip()])


def get_customized_mapping():
    unique_words = set()
    with open(f"./data/{args.dataset}.jsonl", 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            history = data.get('history', [])
            for item in history:
                user_text = item.get('user', '').strip()
                if not user_text:
                    continue
                # cleaned_text = re.sub(r'[^\w\s]', '', user_text).lower()
                words = user_text.split()
                unique_words.update(words)
    word_freq = list(unique_words)
    embedding_path = f"./embeddings/{args.embedding_type}.txt"
    embeddings = []
    idx2word = []
    word2idx = {}

    print(f"Loading embeddings from {embedding_path}...")
    with open(embedding_path, 'r', encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split(" ")
            if len(parts) < 301:
                continue
            word = parts[0]
            try:
                vector = list(map(float, parts[1:]))
            except Exception as e:
                print(f"Error loading vector for {word}: {e}")
                continue

            embeddings.append(vector)
            idx2word.append(word)
            word2idx[word] = len(embeddings) - 1

    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"Loaded {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")

    # 设备配置
    device = torch.device(args.device_id)
    print(f"Using device: {device}")

    # 转换为PyTorch张量并移至GPU
    embeddings_tensor = torch.tensor(embeddings, device=device, dtype=torch.float32)

    # 标准化词向量（如果不是GloVe）
    if args.embedding_type != "glove.840B.300d":
        norm = torch.norm(embeddings_tensor, dim=1, keepdim=True)
        embeddings_tensor = embeddings_tensor / norm
        print("Embeddings normalized.")

    # 初始化映射表
    word_hash = dict()  # 使用普通字典提高性能
    sim_word_dict = dict()
    p_dict = dict()

    # 为高频词构建映射
    print(f"Building customized mapping for {len(word_freq)} words...")
    for i in trange(len(word_freq)):
        word = word_freq[i]
        if word not in word2idx or word in word_hash:
            continue

        word_idx = word2idx[word]
        word_vector = embeddings_tensor[word_idx].unsqueeze(0)  # [1, dim]

        if args.embedding_type == "glove.840B.300d":
            dist = torch.cdist(word_vector, embeddings_tensor, p=2)
            index_list = dist.squeeze(0).argsort()[:args.top_k].cpu().numpy()
        else:
            sim = torch.matmul(word_vector, embeddings_tensor.T)
            index_list = sim.squeeze(0).argsort(descending=True)[:args.top_k].cpu().numpy()

        word_list = [idx2word[x] for x in index_list if x < len(idx2word)]
        embedding_list = embeddings_tensor[index_list].cpu().numpy()

        if not word_list:
            continue

        if args.mapping_strategy == "aggressive":
            if args.embedding_type == "glove.840B.300d":
                sim_dist_list = np.sqrt(((word_vector.cpu().numpy() - embedding_list) ** 2).sum(axis=1))
                min_dist = min(sim_dist_list)
                max_dist = max(sim_dist_list)
                if max_dist - min_dist > 1e-8:
                    sim_scores = [-(x - min_dist) / (max_dist - min_dist) for x in sim_dist_list]
                else:
                    sim_scores = [0.0] * len(sim_dist_list)
            else:
                sim_scores = sim.squeeze(0)[index_list].cpu().numpy()
                min_score = min(sim_scores)
                max_score = max(sim_scores)
                if max_score - min_score > 1e-8:
                    sim_scores = [(x - min_score) / (max_score - min_score) for x in sim_scores]
                else:
                    sim_scores = [0.5] * len(sim_scores)

            sim_tensor = torch.tensor(sim_scores, device=device, dtype=torch.float32)

            tmp = torch.exp(args.eps * sim_tensor / 2).cpu().numpy().astype(np.float64)  # 转高精度NumPy数组
            norm = tmp.sum()
            if norm == 0:
                p_np = np.ones_like(tmp) / len(tmp) if len(tmp) > 0 else np.array([])
            else:
                p_np = tmp / norm  # 高精度归一化
            p = [float(x) for x in p_np]  # 转Python浮点数

            sim_word_dict[word] = word_list
            p_dict[word] = p
        # 保存结果
    os.makedirs(f"./custext/p_dict", exist_ok=True)
    os.makedirs(f"./custext/sim_word_dict", exist_ok=True)

    try:
        with open(f"./custext/p_dict/eps_{args.eps}_top_{args.top_k}.txt",
                  'w') as f:
            json.dump(p_dict, f, ensure_ascii=False, indent=4)
        print(
            f"Probability dictionary saved to p_dict/eps_{args.eps}_top_{args.top_k}.txt")
    except Exception as e:
        print(f"Failed to save p_dict: {e}")

    try:
        with open(
                f"./custext/sim_word_dict/eps_{args.eps}_top_{args.top_k}.txt",
                'w') as f:
            json.dump(sim_word_dict, f, ensure_ascii=False, indent=4)
        print(
            f"Similar word dictionary saved to sim_word_dict/eps_{args.eps}_top_{args.top_k}.txt")
    except Exception as e:
        print(f"Failed to save sim_word_dict: {e}")

    return sim_word_dict, p_dict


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


def generate_new_sentence(sentence, sim_word_dict, p_dict, save_stop_words):
    punct = list(string.punctuation)
    stop_words = load_local_stopwords("./nltk_data/corpora/stopwords/english")

    new_sentence = []

    for i in trange(len(sentence)):
        record = sentence[i].split()
        new_record = []
        for word in record:
            is_single_letter = len(word) == 1 and word.isalpha()  # 单个字母
            is_num = is_number(word)  # 数字
            if is_num or is_single_letter:
                keep_original = True
            else:
                keep_original = save_stop_words and (word in stop_words)
                if word in punct or word not in sim_word_dict:
                    keep_original = True

            if keep_original:
                new_record.append(word)
            else:
                p = p_dict[word]
                new_word = np.random.choice(sim_word_dict[word], 1, p=p)[0]
                new_record.append(new_word)
        new_sentence.append(" ".join(new_record))
    # 返回字符串形式
    return " ".join(new_sentence)
