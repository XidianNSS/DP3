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
    parser.add_argument("--eps", type=float, default=1, help="privacy parameter epsilon")
    parser.add_argument("--methods", type=str, default="santext")

    # 个性化设置
    parser.add_argument("--attack_top_k", type=int, default=10)
    parser.add_argument(
        "--word_embedding_path",
        default='./embeddings/glove.840B.300d.txt',
        type=str,
        help="The pretrained word embedding path. leave it blank if you are using BERT",
    )
    parser.add_argument(
        '--method',
        choices=['SanText', 'SanText_plus'],
        default='SanText_plus',
        help='Sanitized method'
    )
    parser.add_argument(
        '--embedding_type',
        choices=['glove', 'bert'],
        default='glove',
        help='embedding used for sanitization'
    )
    parser.add_argument(
        "--word_embedding_size",
        default=300,
        type=int,
        help="The pretrained word embedding size. leave it blank if you are using BERT",
    )
    parser.add_argument("--p", type=float, default=0.2,
                        help="SanText+: probability of non-sensitive words to be sanitized")
    parser.add_argument("--sensitive_word_percentage", type=float, default=0.5,
                        help="SanText+: how many words are treated as sensitive")
    parser.add_argument("--threads", type=int, default=8, help="number of processors")
    parser.add_argument("--gpu", type=int, default=0)

    return parser
