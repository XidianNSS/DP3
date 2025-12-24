import datetime
from tools import *
from tqdm import tqdm
import random
import logging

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
    f"method:{args.method}, dataset:{args.dataset}, epsilon:{args.eps}, top_k:{args.top_k}, save_stop_words:{args.save_stop_words}")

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
    if os.path.exists(
            f"./custext/p_dict/{args.dataset}_eps_{args.eps}_top_{args.top_k}.txt") and os.path.exists(
        f"./custext/sim_word_dict/{args.dataset}_eps_{args.eps}_top_{args.top_k}.txt"):
        with open(f"./custext/p_dict/{args.dataset}_eps_{args.eps}_top_{args.top_k}.txt",
                  'r') as dic:
            p_dict = json.load(dic)

        with open(f"./custext/sim_word_dict/{args.dataset}_eps_{args.eps}_top_{args.top_k}.txt",
                  'r') as dic:
            sim_word_dict = json.load(dic)
    else:
        sim_word_dict, p_dict = get_customized_mapping()

    if args.dataset == "mt-bench-101":
        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_dialogue_test(data, sim_word_dict, p_dict, result_dict, bert_result_list, knn_result_list)

    if args.dataset == "charp":
        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_charp_test(data, sim_word_dict, p_dict, result_dict, bert_result_list, knn_result_list)

    bert_accuracy(bert_result_list)
    knn_accuracy(knn_result_list)
    accuracy_count(result_dict)
