from typing import Dict
from query_model import *
from utils import *
from attack import *

parser = get_parser()
args = parser.parse_args()


def accuracy_count(result_dict):
    right_count = 0
    total = 0
    for key, value in result_dict.items():
        for item in value:
            if item == "1":
                right_count += 1
            total += 1
    logging.info(f"最终正确回答次数为：{right_count}")
    logging.info(f"最终回答总的次数为：{total}")
    logging.info(f"最终准确率为：{(right_count / total) * 100:.2f}%")
    return


def run_dialogue_test(data: Dict, result_dict, bert_result_list, knn_result_list):
    history = data["history"]
    round = data["round"]
    idx = data["id"]
    task = data["task"]
    list_count = []
    chat_history = init_chat()
    query_table = {}
    history_sentence = ""
    for i in range(round):
        # 当前轮次问询
        current_query = history[i]["user"]
        correct_answer = history[i]["bot"]
        # 之前的轮次的上下文，提示词里没用到
        context_history = history[:i]

        protected_query, query_table = generate_perturbed_sentence(current_query, history_sentence, args.alpha_t,
                                                                   args.eps, query_table)
        # bert攻击和攻击下的得分统计
        f1_score = bert_embedding_attack(current_query, protected_query)
        bert_result_list.append(f1_score)

        history_sentence = history_sentence + " " + current_query

        print(protected_query)
        print(query_table)
        chat_history, result = query_model(protected_query, current_query, correct_answer, chat_history,
                                           context_history, task)
        list_count.append(result)

    # 统计knn攻击token数和成功数量
    all_token, attack_token = knn_attack_dict(query_table)
    knn_result_list.append((attack_token, all_token))

    result_dict[idx] = list_count
