import torch
from transformers import AutoTokenizer, AutoModel
from transformers import BertTokenizer, BertForMaskedLM
import json
import string
import numpy as np
from rouge import Rouge
from args import *

parser = get_parser()
args = parser.parse_args()

# token替换时的全局词表和模型加载
vocab = {}
with open("./embeddings/cl100_embeddings.json", 'r', encoding='utf-8') as f:
    vocabs = json.load(f)
    for word, vec in vocabs.items():
        vocab[word] = torch.tensor(vec, dtype=torch.float32)
all_vocab_words = list(vocab.keys())

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased", cache_dir="./cache", tokenize_parallel=False,
                                          local_files_only=True)

model = AutoModel.from_pretrained("distilbert-base-uncased", cache_dir="./cache", output_attentions=True,
                                  local_files_only=True)
model.eval()
device = torch.device(f"cuda:{args.gpu}")
model = model.to(device)


# 停顿词和标点符号全局加载
def load_local_stopwords(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return set([line.strip() for line in f if line.strip()])


punct = list(string.punctuation)
stop_words = load_local_stopwords("./nltk_data/corpora/stopwords/english")


# Bert攻击时候Bert模型以及攻击类加载
class BertMaskAttack:
    def __init__(self, model_name='bert-base-uncased', max_length=512):
        self.device = torch.device(f"cuda:{args.gpu}")
        self.tokenizer = BertTokenizer.from_pretrained(model_name, unk_token='[UNK]', cache_dir="./cache",
                                                       local_files_only=True)
        self.model = BertForMaskedLM.from_pretrained(model_name, cache_dir="./cache", local_files_only=True).to(
            self.device)
        self.model.eval()
        self.rouge = Rouge()
        self.mask_token = self.tokenizer.mask_token
        self.mask_id = self.tokenizer.mask_token_id
        self.max_length = max_length

    def predict_masked_token(self, text, mask_position):
        """预测指定位置被掩码后的token"""
        tokens = self.tokenizer.tokenize(text)

        # 检查token长度和mask位置有效性
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        if mask_position >= len(tokens):
            return None, None

        original_token = tokens[mask_position]
        tokens[mask_position] = self.mask_token

        # 转换为模型输入格式
        inputs = self.tokenizer.convert_tokens_to_ids(tokens)
        inputs = torch.tensor([inputs]).to(self.device)

        # 模型推理
        with torch.no_grad():
            outputs = self.model(inputs)
            predictions = outputs.logits[0, mask_position]

        # 获取预测概率最高的token
        predicted_index = torch.argmax(predictions).item()
        predicted_token = self.tokenizer.convert_ids_to_tokens([predicted_index])[0]

        return predicted_token, original_token

    def run_attack(self, original_text, perturbed_text):
        """执行掩码攻击并计算token级别的成功率"""
        # 分词原始文本和扰动文本
        original_tokens = self.tokenizer.tokenize(original_text)
        perturbed_tokens = self.tokenizer.tokenize(perturbed_text)

        # 截断超长文本
        if len(original_tokens) > self.max_length:
            original_tokens = original_tokens[:self.max_length]
        if len(perturbed_tokens) > self.max_length:
            perturbed_tokens = perturbed_tokens[:self.max_length]

        # 确保两个分词序列长度一致（必要时截断）
        min_len = min(len(original_tokens), len(perturbed_tokens))
        original_tokens = original_tokens[:min_len]
        perturbed_tokens = perturbed_tokens[:min_len]

        # 初始化预测token列表
        predicted_tokens = perturbed_tokens.copy()

        # 记录成功恢复的token数量和总token数量
        total_tokens = 0
        success_tokens = 0

        # 对扰动文本的每个token进行掩码预测
        for i in range(len(perturbed_tokens)):
            # 创建掩码文本
            masked_tokens = predicted_tokens.copy()
            masked_tokens[i] = self.mask_token
            masked_text = self.tokenizer.convert_tokens_to_string(masked_tokens)

            # 预测掩码位置的token
            predicted_token, _ = self.predict_masked_token(masked_text, i)

            if predicted_token is not None:
                # 更新预测token列表
                predicted_tokens[i] = predicted_token

                # 计算攻击成功率（与原始token比较）
                total_tokens += 1
                if predicted_token == original_tokens[i]:
                    success_tokens += 1

        # 计算token级别的攻击成功率
        attack_success_rate = success_tokens / total_tokens if total_tokens > 0 else 0.0

        # 转换回文本格式
        predicted_text = self.tokenizer.convert_tokens_to_string(predicted_tokens)

        return predicted_text, original_text, attack_success_rate

    def evaluate_attack(self, original_text, predicted_text):
        """使用Rouge-L F1分数评估攻击效果"""
        if predicted_text is None:
            return 0.0

        scores = self.rouge.get_scores(predicted_text, original_text)
        rouge_l_f1 = scores[0]['rouge-l']['f']
        return round(rouge_l_f1, 4)


attacker = BertMaskAttack()

# 加载Knn攻击所需的全局词表
embeddings = []
idx2word = []
word2idx = {}

with open(f"./embeddings/glove.840B.300d.txt", 'r', encoding='utf-8') as lines:
    for line in lines:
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
embeddings_tensor = torch.tensor(embeddings, device=device, dtype=torch.float32)
