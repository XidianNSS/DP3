import datetime
import torch
from tqdm import tqdm
import random
import numpy as np
import os
from args import *
import logging
import json
from tools import *
from utils import *

parser = get_parser()
args = parser.parse_args()

os.makedirs(f"log/{args.method}", exist_ok=True)

log_filename = f"log/{args.method}/{args.method}_{args.dataset}_{args.eps}_{datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')}.txt"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

logging.info(f"-------------参数配置--------------------")
logging.info(
    f" method:{args.method}, dataset:{args.dataset}, epsilon:{args.eps}")

global result_dict
global bert_result_list
global knn_result_list
if __name__ == "__main__":
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    result_dict = {}
    bert_result_list = {}
    knn_result_list = {}

    # 先为每个词做近义词映射
    with open("./embeddings/cl100_embeddings.json", 'r') as f:
        cl100_emb = json.load(f)
        vector_data_json = {k: cl100_emb[k] for k in list(cl100_emb.keys())[:11000]}
        cl100_emb = None
        token_to_vector_dict = {token: np.array(vector) for token, vector in vector_data_json.items()}

    os.makedirs(f"./inferdpt/data", exist_ok=True)

    if not os.path.exists(f'./inferdpt/data/sorted_cl100_embeddings.json'):
        create_vocab_candidates()
    with open('./inferdpt/data/sorted_cl100_embeddings.json', 'r') as f1:
        sorted_cl100_emb = json.load(f1)

    with open('./inferdpt/data/sensitivity_of_embeddings.json', 'r') as f:
        sen_emb = np.array(json.load(f))
    if args.dataset == "mt-bench-101":
        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_dialogue_test(data, token_to_vector_dict, sorted_cl100_emb, sen_emb, args.eps, result_dict,
                                  bert_result_list, knn_result_list)
    if args.dataset == "charp":
        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_charp_test(data, token_to_vector_dict, sorted_cl100_emb, sen_emb, args.eps, result_dict,
                                  bert_result_list, knn_result_list)

    bert_accuracy(bert_result_list)
    knn_accuracy(knn_result_list)
    accuracy_count(result_dict)
