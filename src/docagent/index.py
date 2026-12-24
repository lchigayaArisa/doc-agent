"""索引：把块写到磁盘，加载后重建 BM25。

这里刻意用"人能直接读的 jsonl + 启动时重建"，而不是二进制索引：

- 几百页语料重建只要一秒多，完全够用；
- 切分错了可以直接用编辑器打开看，比翻二进制索引快得多。

等语料涨到几万块、或者要接向量了，再把这一层换成真正的索引库。
到时候 `Retriever` 的接口不变，上层代码不用改。
"""

from __future__ import annotations

import json
from pathlib import Path

from .bm25 import BM25
from .chunker import TARGET_CHARS, Chunk, chunk_files
from .vectors import load_vectors, search_dense

INDEX_PATH = Path("data/index/chunks.jsonl")
RRF_K = 60  # RRF 的平滑常数，原论文取 60
CANDIDATE_POOL = 20  # 混合检索时每路先取多少候选


def summarize(chunks: list[Chunk]) -> dict:
    if not chunks:
        return {"chunks": 0, "avg_chars": 0, "max_chars": 0, "sources": 0, "sections": 0}
    lengths = [len(chunk.text) for chunk in chunks]
    return {
        "chunks": len(chunks),
        "avg_chars": round(sum(lengths) / len(lengths)),
        "max_chars": max(lengths),
        "sources": len({chunk.source for chunk in chunks}),
        "sections": len({(chunk.chapter, chunk.section) for chunk in chunks}),
    }


def build_index(
    paths: list[str],
    out: Path | str = INDEX_PATH,
    target: int = TARGET_CHARS,
) -> tuple[list[Chunk], dict]:
    chunks = chunk_files(paths, target=target)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    return chunks, summarize(chunks)


def load_chunks(path: Path | str = INDEX_PATH) -> list[Chunk]:
    index_path = Path(path)
    if not index_path.is_file():
        raise FileNotFoundError(f"索引不存在：{index_path}，先跑 `doc-agent ingest <语料目录>`")
    return [
        Chunk(**json.loads(line))
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class Retriever:
    """检索入口。上层（CLI / Agent 工具）只跟这个类打交道。

    三种模式：
        bm25   只看词项，对编号、术语最稳
        dense  只看语义，问法和原文措辞不同也能召回
        hybrid 两路各取候选，用 RRF 融合
    """

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]] | None = None,
        embedder=None,
    ) -> None:
        self.chunks = chunks
        self.bm25 = BM25([chunk.text for chunk in chunks])
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def from_index(
        cls,
        path: Path | str = INDEX_PATH,
        with_vectors: bool = False,
        embedder=None,
    ) -> "Retriever":
        chunks = load_chunks(path)
        vectors = None
        if with_vectors:
            vectors, _ = load_vectors()
            if len(vectors) != len(chunks):
                raise ValueError(f"向量数 {len(vectors)} 与块数 {len(chunks)} 不一致，重新跑 `doc-agent embed`")
        return cls(chunks, vectors, embedder)

    def _bm25_ranking(self, query: str, pool: int) -> list[int]:
        return [index for index, _ in self.bm25.search(query, pool)]

    def _dense_ranking(self, query: str, pool: int) -> list[int]:
        if not self.vectors or self.embedder is None:
            raise RuntimeError("dense 模式需要向量索引（doc-agent embed）和 Embedder")
        query_vector = self.embedder.embed([query])[0]
        return [index for index, _ in search_dense(query_vector, self.vectors, pool)]

    def search(self, query: str, k: int = 5, mode: str = "bm25") -> list[tuple[Chunk, float]]:
        query_vector = None
        if mode in {"dense", "hybrid"}:
            if not self.vectors or self.embedder is None:
                raise RuntimeError(f"{mode} 模式需要向量索引（doc-agent embed）和 Embedder")
            query_vector = self.embedder.embed([query])[0]
        return self.search_ranked(query, query_vector, k=k, mode=mode)

    def search_ranked(
        self,
        query: str,
        query_vector: list[float] | None = None,
        k: int = 5,
        mode: str = "bm25",
    ) -> list[tuple[Chunk, float]]:
        """允许外部先批量算好查询向量（评估时 50 个查询一次请求就够）。"""
        if mode == "bm25":
            return [(self.chunks[index], score) for index, score in self.bm25.search(query, k)]

        if mode == "dense":
            if query_vector is None:
                raise RuntimeError("dense 模式缺少查询向量")
            return [
                (self.chunks[index], score)
                for index, score in search_dense(query_vector, self.vectors, k)
            ]

        if mode == "hybrid":
            pool = max(k * 4, CANDIDATE_POOL)
            rankings = [self._bm25_ranking(query, pool)]
            if query_vector is not None:
                rankings.append(
                    [index for index, _ in search_dense(query_vector, self.vectors, pool)]
                )
            fused = rrf_fuse(rankings, k=k)
            return [(self.chunks[index], score) for index, score in fused]

        raise ValueError(f"未知检索模式：{mode}")


def rrf_fuse(rankings: list[list[int]], k: int = 5, rrf_k: int = RRF_K) -> list[tuple[int, float]]:
    """倒数排名融合（Reciprocal Rank Fusion）：score = Σ 1/(rrf_k + rank)。

    只用排名、不用原始分数，因为 BM25 与余弦相似度量纲完全不同，
    直接加权求和等于要调一个没人能解释的系数。
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])[:k]
