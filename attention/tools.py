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


def bert_accuracy(bert_result_list):
    avg_score = round(sum(bert_result_list) / len(bert_result_list), 4) if bert_result_list else 0.0
    logging.info(f"最终bert攻击F1_score为：{avg_score}")
    logging.info(f"------------------------------------")
    return


def knn_accuracy(knn_result_list):
    total_attack = 0.0
    total_all = 0.0

    for attack, all_t in knn_result_list:

        if isinstance(attack, (int, float)) and isinstance(all_t, (int, float)):
            total_attack += attack
            total_all += all_t

    if total_all == 0:
        print("警告：all_token 总和为 0，无法计算比值，返回 0.0000%")
        return "0.0000%"

    ratio = (total_attack / total_all) * 100
    ratio_rounded = round(ratio, 2)
    logging.info(f"最终KNN攻击总的token数量为：{total_all},最终KNN攻击成功的token数量为：{total_attack}")
    logging.info(f"最终KNN攻击成功率为：{ratio_rounded}%")
    logging.info(f"------------------------------------")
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

        chat_history, result = query_model(protected_query, current_query, correct_answer, chat_history,
                                           context_history, task)
        list_count.append(result)

    # 统计knn攻击token数和成功数量
    all_token, attack_token = knn_attack_dict(query_table)
    knn_result_list.append((attack_token, all_token))

    result_dict[idx] = list_count


def run_charp_test(data: Dict, result_dict, bert_result_list, knn_result_list):
    history = data["history"]
    round = data["round"]
    idx = data["row_idx"]
    question = data["question"]
    response = data["response"]
    knowledge = data["knowledge"]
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
        # context_history = history[:i]

        protected_query, query_table = generate_perturbed_sentence(current_query, history_sentence, args.alpha_t,
                                                                   args.eps, query_table)
        chat_history.append({"role": "user", "content": protected_query})
        chat_history.append({"role": "assistant", "content": correct_answer})

        history_sentence = history_sentence + " " + current_query

    protected_query, query_table = generate_perturbed_sentence(question, history_sentence, args.alpha_t,
                                                               args.eps, query_table)
    chat_history, result = query_model(protected_query, question, response, chat_history, knowledge, task)

    f1_score = bert_embedding_attack(question, protected_query)
    bert_result_list.append(f1_score)

    list_count.append(result)
    print(result)
    # 统计knn攻击token数和成功数量
    all_token, attack_token = knn_attack_dict(query_table)
    knn_result_list.append((attack_token, all_token))

    result_dict[idx] = list_count
