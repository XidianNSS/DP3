import json
from typing import List, Dict
from query_model import *
import re
import logging
from args import *
from utils import *
import main

parser = get_parser()
args = parser.parse_args()

logger = logging.getLogger(__name__)


def accuracy_count(result_dict):
    right_count = 0
    total = 0
    for key, value in result_dict.items():
        for item in value:
            if item == "1":
                right_count += 1
            total += 1
    logger.info(f"最终正确回答次数为：{right_count}")
    logger.info(f"最终回答总的次数为：{total}")
    logger.info(f"最终准确率为：{(right_count / total) * 100:.2f}%")
    return


def run_dialogue_test(data: Dict, sim_word_dict, p_dict):
    history = data["history"]
    round = data["round"]
    idx = data["id"]
    list_count = []
    chat_history = init_chat()
    for i in range(round):
        # 当前轮次问询
        current_query = history[i]["user"]
        correct_answer = history[i]["bot"]
        # 之前的轮次的上下文
        context_history = history[:i]

        protected_query = generate_new_sentence(current_query, sim_word_dict, p_dict, args.save_stop_words)

        chat_history, result = query_model(protected_query, current_query, correct_answer, chat_history,
                                           context_history)
        list_count.append(result)
    main.result_dict["idx"] = list_count
