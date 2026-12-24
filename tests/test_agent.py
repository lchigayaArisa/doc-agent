"""Agent 层的离线测试：不联网，用脚本化的假 provider 驱动真实主循环。

真正想锁住的是三个"防作弊"性质，它们不依赖模型：
1. 检索片段拿到的是本地编号，引用编号和块 id 的映射只有本地知道；
2. 模型引用了没检索过的编号，必须能被查出来（fabricated 非空）；
3. 一次提问里多次检索，编号连续、查询记录完整（用来观察改写有没有发生）。
"""

from __future__ import annotations

from agent.llm.base import Message, ToolCall, Usage

from docagent.agent import DocAgent, extract_citations
from docagent.chunker import Chunk


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5, mode: str = "hybrid"):
        self.queries.append(query)
        return [(chunk, 0.1) for chunk in self.chunks[:k]]


class ScriptedProvider:
    """按脚本依次返回消息，模拟模型"先调工具、再作答"。"""

    def __init__(self, script: list[Message]) -> None:
        self.script = list(script)
        self.model = "fake"
        self.last_usage = Usage(prompt_tokens=1, completion_tokens=1)

    def chat(self, messages, tools=None):
        return self.script.pop(0)


def _chunks(count: int = 3) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"book-{index:04d}",
            source="data/book.txt",
            chapter=f"第 {index + 1} 章 工具",
            section="4.2 工具注册",
            line=10 * index,
            text=f"第 {index} 段原文，讲工具注册。",
        )
        for index in range(count)
    ]


def _tool_call(query: str, call_id: str = "call_1") -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id=call_id, name="search_docs", arguments={"query": query})],
    )


def _agent(script: list[Message], chunks: list[Chunk] | None = None, **kwargs) -> DocAgent:
    agent = DocAgent(
        FakeRetriever(chunks or _chunks()),
        provider=ScriptedProvider(script),
        trace_path=None,
        **kwargs,
    )
    return agent


def test_tool_schema_only_requires_query() -> None:
    schema = _agent([]).registry.schemas()[0]["function"]
    assert schema["name"] == "search_docs"
    assert schema["parameters"]["required"] == ["query"]


def test_citation_maps_to_retrieved_chunk() -> None:
    agent = _agent([_tool_call("工具注册"), Message(role="assistant", content="用装饰器注册 [S1]。")])
    result = agent.ask("工具是怎么注册的？")

    assert result.citations == ["S1"]
    assert result.fabricated == []
    assert result.cited_chunks[0].chunk_id == "book-0000"
    assert result.searches[0].query == "工具注册"
    assert result.steps == 2


def test_fabricated_citation_is_detectable() -> None:
    agent = _agent([Message(role="assistant", content="据 [S9] 所述，工具用反射注册。")])
    result = agent.ask("工具怎么注册？")

    # 一次检索都没做，却引用了 S9：这是编造来源，必须被抓出来
    assert result.citations == ["S9"]
    assert result.fabricated == ["S9"]
    assert result.cited_chunks == []
    assert result.searches == []


def test_multiple_searches_keep_continuous_labels() -> None:
    agent = _agent(
        [
            _tool_call("工具注册", "call_1"),
            _tool_call("装饰器 JSON Schema", "call_2"),
            Message(role="assistant", content="装饰器自动生成参数 schema [S2][S4]。"),
        ],
        chunks=_chunks(2),
    )
    result = agent.ask("工具注册时参数是怎么暴露给模型的？")

    assert [record.query for record in result.searches] == ["工具注册", "装饰器 JSON Schema"]
    assert sorted(result.retrieved) == ["S1", "S2", "S3", "S4"]
    assert result.fabricated == []
    assert len(result.cited_chunks) == 2


def test_refusal_without_evidence() -> None:
    agent = _agent([Message(role="assistant", content="资料中没有找到相关内容。")])
    result = agent.ask("作者的年薪是多少？")

    assert result.refused is True
    assert result.citations == []


def test_search_budget_stops_endless_digging() -> None:
    # 模型连着换说法查，超预算后工具不再检索，只回一句"用完，去作答"
    script = [_tool_call(f"第 {i} 种说法", f"call_{i}") for i in range(5)]
    script.append(Message(role="assistant", content="资料中没有找到相关内容。"))
    agent = _agent(script, max_searches=2)
    result = agent.ask("书里有没有讲这个东西？")

    assert len(result.searches) == 2
    assert result.refused is True
    assert result.steps == 6  # 3 次工具调用 + 1 次收尾（每次调用一轮）


def test_extract_citations_keeps_order_and_dedups() -> None:
    assert extract_citations("先 [S2]，再 [S1]，又提到 [S2]，最后 [S10]。") == ["S2", "S1", "S10"]
