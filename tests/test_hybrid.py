import pytest

from docagent.chunker import Chunk
from docagent.index import Retriever, rrf_fuse


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(cid, "a.md", "# 章", "", 1, text)


class StubEmbedder:
    """把查询映射成固定向量，测试里不碰网络。"""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.mapping[text] for text in texts]


def test_rrf_两路都靠前的排第一():
    fused = rrf_fuse([[1, 2, 3], [1, 2, 4]], k=3)

    assert [index for index, _ in fused][:2] == [1, 2]


def test_rrf_只在单路出现的也能进榜():
    fused = rrf_fuse([[1], [2]], k=2)

    assert {index for index, _ in fused} == {1, 2}


def test_rrf_分数随排名单调下降():
    fused = rrf_fuse([[5, 6, 7]], k=3)

    assert fused[0][1] > fused[1][1] > fused[2][1]


def test_dense_模式按向量相似度排序():
    chunks = [
        _chunk("c0", "讲工具调用"),
        _chunk("c1", "讲混合检索"),
    ]
    embedder = StubEmbedder({"混合检索": [1.0, 0.0]})
    retriever = Retriever(chunks, vectors=[[0.0, 1.0], [1.0, 0.0]], embedder=embedder)

    hits = retriever.search("混合检索", k=1, mode="dense")

    assert hits[0][0].chunk_id == "c1"
    assert hits[0][1] == pytest.approx(1.0)


def test_hybrid_模式融合两路结果():
    chunks = [
        _chunk("c0", "讲工具调用"),
        _chunk("c1", "讲混合检索"),
        _chunk("c2", "讲评估体系"),
    ]
    embedder = StubEmbedder({"检索": [1.0, 0.0]})
    retriever = Retriever(
        chunks,
        vectors=[[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]],
        embedder=embedder,
    )

    hits = retriever.search("检索", k=2, mode="hybrid")

    ids = [chunk.chunk_id for chunk, _ in hits]
    assert "c1" in ids


def test_dense_模式缺向量时报错():
    retriever = Retriever([_chunk("c0", "随便")])

    with pytest.raises(RuntimeError):
        retriever.search("随便", mode="dense")
