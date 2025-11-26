import datetime
import torch
import tqdm
from tqdm import tqdm
import random
import numpy as np
import os
from args import *
import logging
import json
from tools import *
from utils import *
from transformers import AutoTokenizer, AutoModel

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
    f"method:{args.method}, dataset:{args.dataset}, epsilon:{args.eps}, num_buckets:{args.num_buckets}, alpha_t:{args.alpha_t}")

global result_dict
global bert_result_list
global knn_result_list
if __name__ == "__main__":
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    result_dict = {}
    bert_result_list = []
    knn_result_list = []

    if args.dataset == "mt-bench-101":
        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm.tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_dialogue_test(data, result_dict, bert_result_list, knn_result_list)

    if args.dataset == "charp":
        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm.tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_charp_test(data, result_dict, bert_result_list, knn_result_list)

    bert_accuracy(bert_result_list)
    knn_accuracy(knn_result_list)
    accuracy_count(result_dict)
