import torch
from transformers import AutoTokenizer, AutoModel
import json
import string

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)


def load_local_stopwords(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return set([line.strip() for line in f if line.strip()])


punct = list(string.punctuation)
stop_words = load_local_stopwords("./nltk_data/corpora/stopwords/english")
