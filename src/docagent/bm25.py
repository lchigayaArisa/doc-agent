"""纯 Python 的 BM25 稀疏检索。

为什么不直接上向量检索：

1. 稀疏检索是稠密检索的对照组。先有 baseline，后面加向量才能说清
   "混合检索到底带来了多少提升"，否则数字没有意义。
2. BM25 对"编号、术语、专有名词"特别稳——查 `2.3.4` 或 `bge-m3` 这类
   词，向量检索常常召回不到字面完全匹配的段落。
3. 零依赖，一个类就能讲清楚。

中文切分用"字符二元组"：不需要词典，对"上下文压缩""工具调用"这类术语
的效果接近专业分词器，代价是索引体积略大。
"""

from __future__ import annotations

import math
import re
from collections import Counter

ASCII_WORD = re.compile(r"[a-z0-9_]+")
CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英文数字按词切，中文按二元组切。"""
    lowered = text.lower()
    tokens = ASCII_WORD.findall(lowered)
    for run in CJK_RUN.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class BM25:
    """标准 BM25（k1 控制词频饱和，b 控制长度归一化）。"""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(doc) for doc in docs]
        self.doc_len = [len(tokens) for tokens in self.doc_tokens]
        self.n = len(docs)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.term_freq = [Counter(tokens) for tokens in self.doc_tokens]

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freq:
            doc_freq.update(tf.keys())
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def score(self, query: str, doc_index: int) -> float:
        tokens = tokenize(query)
        if not tokens:
            return 0.0
        tf = self.term_freq[doc_index]
        dl = self.doc_len[doc_index] or 1
        total = 0.0
        for term in tokens:
            freq = tf.get(term)
            if not freq:
                continue
            idf = self.idf.get(term, 0.0)
            denominator = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            total += idf * freq * (self.k1 + 1) / denominator
        return total

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        """返回 [(doc_index, score)]，按分数降序，只保留有命中的。"""
        scored = [
            (index, self.score(query, index))
            for index in range(self.n)
        ]
        hits = [(index, value) for index, value in scored if value > 0]
        hits.sort(key=lambda item: -item[1])
        return hits[:k]
