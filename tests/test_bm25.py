from docagent.bm25 import BM25, tokenize
from docagent.index import Retriever
from docagent.chunker import Chunk


def test_中文按二元组切分():
    tokens = tokenize("上下文压缩")

    assert "上下" in tokens
    assert "下文" in tokens
    assert "压缩" in tokens


def test_英文按词切分且小写():
    assert tokenize("Agent Loop") == ["agent", "loop"]


def test_单字中文不会丢():
    assert "人" in tokenize("人")


def test_bm25_能把含关键词的文档排到第一():
    docs = [
        "工具调用的参数校验应该由 schema 完成。",
        "分块策略决定了检索质量，标题层级是天然的边界。",
        "评估体系包含成功率与平均步数。",
    ]
    bm25 = BM25(docs)

    hits = bm25.search("分块", k=2)

    assert hits[0][0] == 1


def test_bm25_无命中返回空():
    bm25 = BM25(["只有这一句"])

    assert bm25.search("量子纠缠") == []


def test_retriever_返回块对象与分数():
    chunks = [
        Chunk("c1", "a.md", "# 甲", "", 1, "向量检索擅长语义相近的问法。"),
        Chunk("c2", "a.md", "# 乙", "", 10, "稀疏检索保住关键词与专有名词。"),
    ]
    retriever = Retriever(chunks)

    hits = retriever.search("关键词", k=1)

    assert hits[0][0].chunk_id == "c2"
    assert hits[0][1] > 0
