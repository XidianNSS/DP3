import torch
import numpy as np
import string
import unicodedata
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
from args import *
from global_config import (
    tokenizers, model
)

parser = get_parser()
args = parser.parse_args()


class CAPE:
    def __init__(self,
                 model_name: str = "bert-base-uncased",
                 lambda_L: float = 0.5,
                 lambda_D: float = 1.0,
                 num_buckets: int = 50,
                 epsilon: float = 1.0,
                 calibration_samples: int = 1000,  # 用于校准logits裁剪边界
                 ):
        """初始化CAPE机制"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = tokenizers
        self.model = model
        self.model.to(self.device)

        self.vocab_size = len(self.tokenizer)
        self.lambda_L = lambda_L
        self.lambda_D = lambda_D
        self.num_buckets = num_buckets
        self.epsilon = epsilon
        self.embedding_matrix = self.model.roberta.embeddings.word_embeddings.weight.to(self.device) \
            if "roberta" in model_name else self.model.bert.embeddings.word_embeddings.weight.to(self.device)

        # 校准logits裁剪边界
        self.logit_clip_bound = self._calibrate_logit_bound(calibration_samples)
        self.bucket_boundaries = None

        # 受保护token设置（与原文一致：179个NLTK停用词+32个标点）
        self.protected_tokens = set(
            list(string.punctuation) + load_local_stopwords("./nltk_data/corpora/stopwords/english")
        )
        self.protected_token_ids = set(
            self.tokenizer.convert_tokens_to_ids(token)
            for token in self.protected_tokens
        )
        self.valid_token_ids = [
            idx for idx in range(self.vocab_size)
            if not self._is_special_token(idx)
               and idx != self.tokenizer.unk_token_id
               and self._is_valid_token_id(idx)
        ]

    def _calibrate_logit_bound(self, num_samples: int) -> float:
        """校准logits裁剪边界（原文4.1.1节）"""
        logits_list = []
        for _ in range(min(num_samples, 100)):
            dummy_text = " ".join([self.tokenizer.unk_token] * np.random.randint(5, 20))
            inputs = self.tokenizer(dummy_text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
            logits_list.append(torch.max(logits).item())

        # 取95%分位值作为裁剪边界
        return np.percentile(logits_list, 95) if logits_list else 10.0

    def _compute_mixed_utility(self, token_id: int, context_logits: torch.Tensor) -> torch.Tensor:
        """计算混合效用函数（与原文一致）"""
        # 1. 计算上下文logits (L_r)并裁剪
        clipped_logits = torch.clamp(context_logits, min=0, max=self.logit_clip_bound)  # 原文式(7)
        exp_logits = torch.exp(clipped_logits)  # 指数化增强差异

        # 2. 计算token距离得分 (D)
        distance_scores = self._compute_token_distance(token_id)

        # 3. 乘法结合（与原文一致）
        mixed_scores = torch.pow(exp_logits, self.lambda_L) * torch.pow(distance_scores, self.lambda_D)

        # 归一化到[0,1]
        return (mixed_scores - torch.min(mixed_scores)) / (
                torch.max(mixed_scores) - torch.min(mixed_scores) + 1e-8
        )

    def _compute_context_log(self, full_sentence_tokens: list, target_position: int) -> torch.Tensor:
        """
        修改为在完整句子中计算上下文logits
        接收完整句子的子词列表和目标位置
        """
        # 创建带mask的完整句子输入
        masked_sentence = full_sentence_tokens.copy()
        masked_sentence[target_position] = self.tokenizer.mask_token
        input_ids = self.tokenizer.convert_tokens_to_ids(masked_sentence)
        input_tensor = torch.tensor([input_ids]).to(self.device)

        # 获取mask位置的logits（在完整句子语境中）
        with torch.no_grad():
            outputs = self.model(input_tensor)
            logits = outputs.logits  # 形状: (1, seq_len, vocab_size)

        # 返回mask位置的logits
        return logits[0, target_position]  # 形状: (vocab_size,)

    def perturb_token(self, full_sentence_tokens: list, target_position: int) -> int:
        """
        修改token扰动逻辑，接收完整句子和目标位置
        在完整句子语境中计算logits
        """
        # 1. 获取完整句子上下文的logits
        context_logits = self._compute_context_log(full_sentence_tokens, target_position)

        # 2. 计算混合效用得分
        original_token_id = self.tokenizer.convert_tokens_to_ids(full_sentence_tokens[target_position])
        utility_scores = self._compute_mixed_utility(original_token_id, context_logits)

        # 3. 分桶采样（与原文一致）
        return self._bucket_sampling(utility_scores, original_token_id)

    def _bucket_sampling(self, utility_scores: torch.Tensor, token_id: int = None) -> int:
        """分桶采样机制（与原文算法1和算法2一致）"""
        scores_np = utility_scores.detach().cpu().numpy()
        valid_mask = np.isin(np.arange(len(scores_np)), self.valid_token_ids)
        valid_scores = scores_np[valid_mask]

        if len(valid_scores) == 0:
            return token_id if token_id is not None else np.random.choice(self.valid_token_ids)

        # 动态计算桶边界
        u_min, u_max = np.min(valid_scores), np.max(valid_scores)
        bucket_width = (u_max - u_min) / self.num_buckets if u_max > u_min else 1e-8
        bucket_boundaries = [u_min + i * bucket_width for i in range(self.num_buckets + 1)]

        # 分配token到桶（算法1）
        bucket_indices = np.digitize(scores_np, bucket_boundaries[1:-1])
        buckets = []
        for i in range(self.num_buckets):
            bucket_mask = (bucket_indices == i) & valid_mask
            if np.any(bucket_mask):
                bucket_tokens = np.where(bucket_mask)[0]
                bucket_mean = np.mean(scores_np[bucket_tokens])  # 桶代表得分为平均值
                buckets.append((bucket_mean, bucket_tokens))

        if not buckets:
            return token_id if token_id is not None else np.random.choice(self.valid_token_ids)

        # 计算桶权重（考虑隐私预算增量epsilon'）
        bucket_means, bucket_token_lists = zip(*buckets)
        bucket_sizes = [len(tokens) for tokens in bucket_token_lists]
        max_size_ratio = np.max(bucket_sizes) / np.min(bucket_sizes) if len(bucket_sizes) > 1 else 1.0
        epsilon_prime = np.log(max_size_ratio)  # 桶大小差异带来的隐私预算增量

        # 计算桶采样概率（与原文式(11)一致）
        bucket_weights = np.exp((self.epsilon / (2 * (1 + epsilon_prime))) * np.array(bucket_means))
        bucket_probabilities = bucket_weights / np.sum(bucket_weights)

        # 采样桶并选择token（算法2）
        selected_idx = np.random.choice(len(buckets), p=bucket_probabilities)
        selected_bucket_tokens = bucket_token_lists[selected_idx]

        # 从选中的桶中均匀采样
        return np.random.choice(selected_bucket_tokens)

    # 以下方法保持不变，但增加了完整句子上下文的传递
    def _is_valid_token_id(self, token_id: int) -> bool:
        if self._is_special_token(token_id):
            return False
        if token_id == self.tokenizer.unk_token_id:
            return False
        try:
            token_str = self.tokenizer.convert_ids_to_tokens([token_id])[0]
            if not token_str or token_str.strip() == "":
                return False
            if any(unicodedata.category(c).startswith('C') for c in token_str):
                return False
            if not all(c.isascii() or c in string.punctuation for c in token_str):
                return False
            return True
        except Exception:
            return False

    def perturb_text(self, text: str, query_list):
        # 1. 对整个句子进行分词，获取完整子词列表
        full_sentence_tokens = self.tokenizer.tokenize(text)

        # 2. 建立单词与子词位置的映射关系
        words = text.split()
        word_mapping = []
        current_pos = 0

        for word in words:
            # 处理带标点的单词
            pure_word = word.strip(string.punctuation)
            if not pure_word:  # 纯标点
                word_mapping.append({
                    "original_word": word,
                    "start_pos": current_pos,
                    "length": 0,
                    "is_protected": True
                })
                continue

            # 判断是否为受保护词
            is_num = is_number(word)
            is_single_letter = (len(word) == 1) and word.isalpha()
            is_protected = pure_word.lower() in self.protected_tokens or is_num or is_single_letter

            # 获取该单词的子词
            word_subtokens = self.tokenizer.tokenize(pure_word)
            word_length = len(word_subtokens)

            word_mapping.append({
                "original_word": word,
                "start_pos": current_pos,
                "length": word_length,
                "is_protected": is_protected,
                "subtokens": word_subtokens
            })

            current_pos += word_length

        # 3. 对每个单词进行扰动
        perturbed_tokens = full_sentence_tokens.copy()
        for mapping in word_mapping:
            if mapping["is_protected"] or mapping["length"] == 0:
                continue

            # 处理单词中的每个子词
            for sub_idx in range(mapping["length"]):
                # 计算该子词在完整句子中的绝对位置
                absolute_pos = mapping["start_pos"] + sub_idx

                # 跳过超出范围的位置（安全检查）
                if absolute_pos >= len(perturbed_tokens):
                    continue

                current_token = perturbed_tokens[absolute_pos]
                token_id = self.tokenizer.convert_tokens_to_ids(current_token)

                # 检查是否需要跳过
                if (token_id in self.protected_token_ids or
                        self._is_special_token(token_id) or
                        token_id == self.tokenizer.unk_token_id):
                    continue

                # 在完整句子中扰动当前子词
                perturbed_id = self.perturb_token(perturbed_tokens, absolute_pos)
                perturbed_token = self.tokenizer.convert_ids_to_tokens([perturbed_id])[0]

                # 验证扰动结果
                if (perturbed_id != self.tokenizer.unk_token_id and
                        not self._is_special_token(perturbed_id)):
                    perturbed_tokens[absolute_pos] = perturbed_token
                    query_list.append((current_token, perturbed_token))

        # 4. 将扰动后的子词列表转换回文本
        if self.tokenizer.is_fast:
            perturbed_text = self.tokenizer.convert_tokens_to_string(perturbed_tokens)
        else:
            combined = []
            for token in perturbed_tokens:
                if token.startswith('##'):
                    if combined:
                        combined[-1] += token[2:]
                    else:
                        combined.append(token[2:])
                else:
                    combined.append(token)
            perturbed_text = ' '.join(combined)
        return perturbed_text, query_list

    def _is_special_token(self, token_id: int) -> bool:
        token = self.tokenizer.convert_ids_to_tokens([token_id])[0]
        return token in self.tokenizer.all_special_tokens or token.startswith("[unused")

    def _compute_token_distance(self, token_id: int) -> torch.Tensor:
        target_embedding = self.embedding_matrix[token_id]
        distances = torch.norm(self.embedding_matrix - target_embedding, dim=1)
        normalized_distances = (distances - torch.min(distances)) / (
                torch.max(distances) - torch.min(distances) + 1e-8
        )
        return torch.exp(-normalized_distances)


def load_local_stopwords(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return [line.strip() for line in f.readlines()]
    except FileNotFoundError:
        print(f"警告: 停用词文件未找到，使用空列表代替")
        return []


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


def cape_perturbation(sentence, query_list, model_name="bert-base-uncased",
                      lambda_L=0.5, lambda_D=1.0, num_buckets=50):
    cape = CAPE(
        model_name=model_name,
        lambda_L=lambda_L,
        lambda_D=lambda_D,
        num_buckets=num_buckets,
        epsilon=args.eps
    )
    protected_query, query_list = cape.perturb_text(sentence, query_list)
    return protected_query, query_list
