import torch
from utils import *
from args import *
import logging
import os
import datetime
from tools import *
from tqdm import tqdm

parser = get_parser()
args = parser.parse_args()

os.makedirs(f"log/{args.method}", exist_ok=True)

log_filename = f"log/{args.method}/{args.method}_{args.datasets}_{args.eps}_{datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')}.txt"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
result_dict = {}

if __name__ == "__main__":
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    # 先为每个词做近义词映射
    if os.path.exists(
            f"./custext/p_dict/eps_{args.eps}_top_{args.top_k}.txt") and os.path.exists(
        f"./custext/sim_word_dict/eps_{args.eps}_top_{args.top_k}.txt"):
        with open(f"./custext/p_dict/eps_{args.eps}_top_{args.top_k}.txt",
                  'r') as dic:
            p_dict = json.load(dic)

        with open(f"./custext/sim_word_dict/{args.embedding_type}/aggressive/eps_{args.eps}_top_{args.top_k}.txt",
                  'r') as dic:
            sim_word_dict = json.load(dic)
    else:
        sim_word_dict, p_dict = get_customized_mapping()

    with open(f"./data/{args.dataset}.jsonl", 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line)
            run_dialogue_test(data, sim_word_dict, p_dict)
    global result_dict
    accuracy_count(result_dict)
