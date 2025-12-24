import logging
from args import *
import torch
from tqdm import tqdm
from utils import *
from tools import *
import datetime

parser = get_parser()
args = parser.parse_args()

os.makedirs(f"log/{args.methods}", exist_ok=True)

log_filename = f"log/{args.methods}/{args.methods}_{args.dataset}_{args.eps}_{datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')}.txt"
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
    f"method:{args.methods}, dataset:{args.dataset}, epsilon:{args.eps}")

global result_dict
global bert_result_list
global knn_result_list
if __name__ == "__main__":
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    contents = {}
    result_dict = {}
    bert_result_list = {}
    knn_result_list = {}
    if args.embedding_type == "glove":
        num_lines = sum(1 for _ in open(args.word_embedding_path))
        logging.info("Loading Word Embedding File: %s" % args.word_embedding_path)
        with open(args.word_embedding_path) as f:
            line = f.readline().rstrip().split(' ')
            if len(line) != 2:
                f.seek(0)
            for row in tqdm(f, total=num_lines - 1):
                content = row.rstrip().split(' ')
                cur_word = word_normalize(content[0])
                emb = [float(i) for i in content[1:]]
                contents[cur_word] = emb
    if args.dataset == "mt-bench-101":
        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/{args.dataset}(GR_MR).jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_dialogue_test(data, result_dict, contents,bert_result_list, knn_result_list)

    if args.dataset == "charp":
        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        with open(f"./data/charp_new.jsonl", 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="处理数据"):
                data = json.loads(line)
                run_charp_test(data, result_dict, contents,bert_result_list, knn_result_list)
    bert_accuracy(bert_result_list)
    knn_accuracy(knn_result_list)
    accuracy_count(result_dict)
