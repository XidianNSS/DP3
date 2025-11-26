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
    parser.add_argument("--method", type=str, default="our_method")

    # 个性化设置
    parser.add_argument("--attack_top_k", type=int, default=10)
    parser.add_argument("--alpha_t", type=float, default=0.5)
    parser.add_argument("--embedding_type", type=str, default="cl100_embeddings")
    parser.add_argument("--num_buckets", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    return parser
