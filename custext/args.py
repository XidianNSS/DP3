import os
import argparse


def get_parser():
    parser = argparse.ArgumentParser()
    # 通用设置
    parser.add_argument(
        '--dataset',
        choices=['mt-bench-101', 'charp'],
        default='mt-bench-101'
    )
    parser.add_argument("--device_id", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=1.0)
    parser.add_argument("--method", type=str, default="custext")

    # 个性化设置
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--attack_top_k", type=int, default=10)
    parser.add_argument("--embedding_type", type=str, default="glove.840B.300d")
    parser.add_argument("--mapping_strategy", type=str, default="aggressive")
    parser.add_argument("--privatization_strategy", type=str, default="s1")
    parser.add_argument("--save_stop_words", type=bool, default=False)
    parser.add_argument("--gpu", type=int, default=0)

    return parser
