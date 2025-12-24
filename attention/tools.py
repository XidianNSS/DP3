from typing import Dict

from rouge_score import rouge_scorer

from query_model import *
from layer_utils import *
from attack import *

parser = get_parser()
args = parser.parse_args()


# def accuracy_count(result_dict):
#     right_count = 0
#     total = 0
#     for key, value in result_dict.items():
#         for item in value:
#             if item == "1":
#                 right_count += 1
#             total += 1
#     logging.info(f"最终正确回答次数为：{right_count}")
#     logging.info(f"最终回答总的次数为：{total}")
#     logging.info(f"最终准确率为：{(right_count / total) * 100:.2f}%")
#     return
#
#
# def bert_accuracy(bert_result_list):
#     avg_score = round(sum(bert_result_list) / len(bert_result_list), 4) if bert_result_list else 0.0
#     logging.info(f"最终bert攻击F1_score为：{avg_score}")
#     logging.info(f"------------------------------------")
#     return
#
#
# def knn_accuracy(knn_result_list):
#     total_attack = 0.0
#     total_all = 0.0
#
#     for attack, all_t in knn_result_list:
#
#         if isinstance(attack, (int, float)) and isinstance(all_t, (int, float)):
#             total_attack += attack
#             total_all += all_t
#
#     if total_all == 0:
#         print("警告：all_token 总和为 0，无法计算比值，返回 0.0000%")
#         return "0.0000%"
#
#     ratio = (total_attack / total_all) * 100
#     ratio_rounded = round(ratio, 2)
#     logging.info(f"最终KNN攻击总的token数量为：{total_all},最终KNN攻击成功的token数量为：{total_attack}")
#     logging.info(f"最终KNN攻击成功率为：{ratio_rounded}%")
#     logging.info(f"------------------------------------")
#     return

def accuracy_count(result_dict):
    # 步骤1：确定最大层数（所有列表的最大长度）
    max_layer = max(len(lst) for lst in result_dict.values()) if result_dict else 0

    # 步骤2：初始化各层的统计数据（正确数、总数）
    layer_stats = {}
    for layer in range(1, max_layer + 1):  # 层数从1开始计数（对应索引0开始）
        layer_stats[layer] = {"correct": 0, "total": 0}

    # 步骤3：遍历每个列表，统计各层数据
    for lst in result_dict.values():
        for idx, val in enumerate(lst):
            current_layer = idx + 1  # 索引0 → 层1，索引1 → 层2...
            layer_stats[current_layer]["total"] += 1
            if val == "1":
                layer_stats[current_layer]["correct"] += 1

    # 步骤4：计算各层准确率
    layer_accuracy = {}
    for layer, stats in layer_stats.items():
        total = stats["total"]
        correct = stats["correct"]
        if total == 0:
            layer_accuracy[layer] = 0.0  # 无数据的层准确率为0
        else:
            layer_accuracy[layer] = correct / total

    print("各层准确率：")
    for layer, acc in layer_accuracy.items():
        stats = layer_stats[layer]
        logging.info(f"最终准确率：第{layer}层：正确数={stats['correct']}, 总数={stats['total']}, 准确率={acc:.2%}")


def bert_accuracy(bert_result_dict):
    max_layer = max(len(acc_list) for acc_list in bert_result_dict.values()) if bert_result_dict else 0

    # 步骤2：初始化各层的准确率列表（存储每个层的所有分组准确率）
    layer_accs = {layer: [] for layer in range(1, max_layer + 1)}

    # 步骤3：遍历每个分组，收集各层的准确率
    for acc_list in bert_result_dict.values():
        for idx, acc in enumerate(acc_list):
            current_layer = idx + 1  # 索引0→层1，索引1→层2...
            layer_accs[current_layer].append(acc)

    # 步骤4：计算各层平均准确率
    layer_avg_acc = {}
    for layer, acc_list in layer_accs.items():
        if not acc_list:  # 该层无数据
            layer_avg_acc[layer] = 0.0
            print(f"层 {layer}：无准确率数据，平均准确率为 0.0")
            continue
        # 计算平均值
        avg_acc = sum(acc_list) / len(acc_list)
        layer_avg_acc[layer] = avg_acc
        # 输出详细信息（保留4位小数，百分比格式）
        logging.info(f"bert攻击：第{layer}层 ：攻击成功率={avg_acc:.4f} ({avg_acc:.2%})")


def knn_accuracy(knn_result_dict):
    max_layer = max(len(tuple_list) for tuple_list in knn_result_dict.values()) if knn_result_dict else 0

    # 步骤2：初始化各层统计数据（总攻击成功数、总攻击数）
    layer_stats = {
        layer: {"total_attack_success": 0, "total_attack_count": 0}
        for layer in range(1, max_layer + 1)
    }

    # 步骤3：遍历每个分组，统计各层数据
    for tuple_list in knn_result_dict.values():
        for idx, (success_num, total_num) in enumerate(tuple_list):
            # 跳过总攻击数为0的无效数据，避免除零错误
            if total_num == 0:
                continue
            current_layer = idx + 1  # 索引0→层1，索引1→层2...
            layer_stats[current_layer]["total_attack_success"] += success_num
            layer_stats[current_layer]["total_attack_count"] += total_num

    # 步骤4：计算各层准确率（攻击成功数 / 总攻击数）
    layer_accuracy = {}
    for layer, stats in layer_stats.items():
        total_attack = stats["total_attack_count"]
        total_success = stats["total_attack_success"]
        if total_attack == 0:
            layer_accuracy[layer] = 0.0
            print(f"层 {layer}：无有效攻击数据，准确率为 0%")
            continue
        # 核心修改：准确率 = 攻击成功数 / 总攻击数
        accuracy = total_success / total_attack
        layer_accuracy[layer] = accuracy
        # 输出详细信息（保留2位小数，百分比格式）
        logging.info(f"KNN攻击:第 {layer}层：总攻击数={total_attack}, 攻击成功数={total_success}, 攻击成功率为={accuracy:.2%}")


def calculate_rouge_l_f1(reference, candidate):
    try:
        scocer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        scores = scocer.score(reference, candidate)
        rouge_l_f1 = scores['rougeL'].fmeasure

        return round(rouge_l_f1, 4)
    except Exception as e:
        print(e)
        return None


def run_dialogue_test(data: Dict, result_dict, bert_result_list, knn_result_list):
    history = data["history"]
    round = data["round"]
    idx = data["id"]
    task = data["task"]
    list_count = []
    chat_history = init_chat()
    query_table = {}
    bert = []
    knn = []
    history_sentence = ""
    for i in range(round):
        # 当前轮次问询
        current_query = history[i]["user"]
        correct_answer = history[i]["bot"]
        # 之前的轮次的上下文，提示词里没用到
        context_history = history[:i]
        temporary_table = {}

        protected_query, query_table, temporary_table = generate_perturbed_sentence(current_query, history_sentence,
                                                                                    args.alpha_t,
                                                                                    args.eps, query_table,
                                                                                    temporary_table)

        f1_score = bert_embedding_attack(current_query, protected_query)
        # bert_result_list.append(f1_score)
        bert.append(f1_score)

        history_sentence = history_sentence + " " + current_query

        chat_history, result = query_model(protected_query, current_query, correct_answer, chat_history,
                                           context_history, task)
        all_token, attack_token = knn_attack_dict(temporary_table)
        knn.append((attack_token, all_token))
        list_count.append(result)

    bert_result_list[idx] = bert
    knn_result_list[idx] = knn
    # 统计knn攻击token数和成功数量
    # all_token, attack_token = knn_attack_dict(query_table)
    # knn_result_list.append((attack_token, all_token))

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
        # chat_history.append({"role": "user", "content": protected_query})
        # chat_history.append({"role": "assistant", "content": correct_answer})
        #
        # history_sentence = history_sentence + " " + current_query

    protected_query, query_table = generate_perturbed_sentence(question, history_sentence, args.alpha_t,
                                                               args.eps, query_table)

    scores = calculate_rouge_l_f1(question, protected_query)
    if scores is not None:
        bert_result_list.append(scores)
    # chat_history, result = query_model(protected_query, question, response, chat_history, knowledge, task)
    #
    # f1_score = bert_embedding_attack(question, protected_query)
    # bert_result_list.append(f1_score)
    #
    # list_count.append(result)
    # # 统计knn攻击token数和成功数量
    # all_token, attack_token = knn_attack_dict(query_table)
    # knn_result_list.append((attack_token, all_token))
    #
    # result_dict[idx] = list_count
