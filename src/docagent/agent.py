"""把检索接进 Agent：模型自己决定查什么、查几次，并按编号引用证据。

三个约束都在这一层落地，而不是靠"提示词请求模型别乱说"：

1. 查询改写：检索是一个工具，模型可以先粗查、看清了返回什么再换词重查。
   提示词明确要求"口语化的问题先换成书里的术语，没查到就换同义词/拆子问题"，
   而不是把用户原句原样丢给检索。
2. 强制引用：每次检索返回的片段带一个全局编号 `[S1]`、`[S2]`……
   编号到块的映射只存在本地（`DocAgent.retrieved`）。
   模型即便凭空写一个 `[S9]`，事后也能立刻查出"本次根本没检索过这个编号"——
   所以"引用未编造率"是可客观计算的，不依赖人看。
3. 证据不足拒答：检索分数不能用来判拒答。
   混合检索用 RRF 只累加名次，top1 分数在"可回答"和"应拒答"题上几乎一样
   （见 `eval/run_retrieval_eval.py` 输出的分数分布），
   所以这里不做阈值判断，而是把"证据够不够"交给看完原文的模型自己说。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from agent.llm.base import Usage
from agent.llm.openai_compat import OpenAICompatProvider
from agent.loop import AgentLoop
from agent.tools.registry import ToolRegistry
from agent.trace import Tracer

from .chunker import Chunk
from .index import Retriever

MAX_STEPS = 8
MAX_SEARCHES = 6  # 单题检索预算：防止"一直查却查不到"把步数耗尽
DEFAULT_K = 5
TRACE_PATH = Path("reports/agent_trace.jsonl")

SYSTEM_PROMPT = """你是 doc-agent，一个只依据给定知识库回答问题的助手。

你有一个工具 search_docs(query, k)：在知识库中检索原文片段，
返回结果里每个片段都带编号和来源，例如：

    [S3] 来源：data/book.txt > 第 4 章 工具 > 4.2 工具注册
    正文……

必须遵守的流程：

1. 先检索，再回答。任何结论都要有检索结果支撑，不得凭记忆或常识作答。
2. 允许改写查询、多次检索：
   - 用户的问题通常是口语化的，先换成书里更可能出现的术语
     （例如"工具是怎么注册的"换成"工具注册 装饰器 JSON Schema"）；
   - 第一次结果不相关，就换同义词、换更具体的术语，或把问题拆成两个子问题再查；
   - 一个问题涉及多个方面时，分几次检索，不要一次问一大串。
3. 引用格式：每个论断句末用 [S编号] 标注依据，编号只能来自本轮检索返回的片段。
   不得自己发明编号，不得写出检索结果里没有的书名或章节名。
4. 证据不足必须拒答：检索结果里没有能回答这个问题本身的原文时，
   直接回答"资料中没有找到相关内容"，并简要说明缺什么；
   不要用无关片段拼凑答案，不要用常识把空缺补上。
5. 回答用中文，先给结论再给依据，忠实于原文，不要过度演绎。

提醒：检索分数只反映名次融合结果，不代表相关性高低，
不要用分数判断证据够不够，要看片段内容本身。
"""

CITATION_RE = re.compile(r"\[S(\d+)\]")

# 判定"这句话是在拒答"的标记词。这是启发式规则，只用于统计，
# 具体判定口径写在 README 里，不假装它是严格的语义判断。
REFUSAL_MARKERS = (
    "资料中没有",
    "资料里没有",
    "没有找到相关",
    "未提及",
    "没有提及",
    "无法回答",
    "资料未包含",
    "不包含相关",
    "知识库中没有",
)


@dataclass
class SearchRecord:
    """一次检索调用的记录，用来观察模型到底改了几次查询。"""

    query: str
    mode: str
    top_score: float
    labels: list[str]


@dataclass
class AnswerResult:
    answer: str
    citations: list[str]
    retrieved: dict[str, Chunk]
    searches: list[SearchRecord] = field(default_factory=list)
    steps: int = 0
    stopped_reason: str = "final"
    usage: Usage = field(default_factory=Usage)
    error: str | None = None

    @property
    def fabricated(self) -> list[str]:
        """模型引用了、但本轮检索根本没返回过的编号。"""
        return [label for label in self.citations if label not in self.retrieved]

    @property
    def cited_chunks(self) -> list[Chunk]:
        return [self.retrieved[label] for label in self.citations if label in self.retrieved]

    @property
    def refused(self) -> bool:
        """判定口径：拒答表述出现在答案开头（前 120 字）。

        只看开头是刻意的：真拒答会把"没有"放在第一句；
        而"先答主问题、末尾补充说明某一部分资料没写"属于部分作答，不算拒答。
        """
        return any(marker in self.answer[:120] for marker in REFUSAL_MARKERS)


def extract_citations(answer: str) -> list[str]:
    """按出现顺序取出引用的编号，去重。"""
    seen: list[str] = []
    for number in CITATION_RE.findall(answer):
        label = f"S{int(number)}"
        if label not in seen:
            seen.append(label)
    return seen


def build_provider() -> OpenAICompatProvider:
    """复用运行时的 OpenAI 兼容层，只把环境变量名换成 LLM_*。

    项目一用 AGENT_* 命名，这里刻意不改内核的代码：
    适配放在项目二的边界上，比改动内核更便宜，也让两个项目可以独立配置。
    """
    return OpenAICompatProvider(
        model=os.getenv("LLM_MODEL") or "deepseek-chat",
        base_url=os.getenv("LLM_BASE_URL") or "https://api.deepseek.com/v1",
        api_key=os.getenv("LLM_API_KEY") or os.getenv("AGENT_API_KEY", ""),
    )


class DocAgent:
    def __init__(
        self,
        retriever: Retriever,
        provider=None,
        max_steps: int = MAX_STEPS,
        max_searches: int = MAX_SEARCHES,
        trace_path: str | Path | None = TRACE_PATH,
        verbose: bool = False,
    ) -> None:
        self.retriever = retriever
        self.retrieved: dict[str, Chunk] = {}
        self.searches: list[SearchRecord] = []
        self.max_searches = max_searches
        self._counter = 0

        self.registry = ToolRegistry()
        self.registry.register(
            self.search_docs,
            description=(
                "在知识库中检索原文片段。每次返回若干带编号 [S1] 和来源的片段。"
                "第一次没找到相关内容时，改写查询（换术语、换同义词、拆成子问题）后再调用。"
            ),
        )
        self.provider = provider or build_provider()
        self.loop = AgentLoop(
            provider=self.provider,
            registry=self.registry,
            system_prompt=SYSTEM_PROMPT,
            max_steps=max_steps,
            budget_tokens=16000,
            tracer=Tracer(trace_path),
            verbose=verbose,
        )

    def search_docs(self, query: str, k: int = DEFAULT_K) -> str:
        """在知识库中检索相关片段（可多次调用，换不同说法效果更好）。"""
        if len(self.searches) >= self.max_searches:
            # 检索预算耗尽不是错误，而是产品约束：
            # 实测有题目会连续换十几个说法也查不到（语料里根本没有），
            # 不设上限就会把步数烧光，最后连"资料里没有"都说不出口。
            return (
                f"本轮检索次数已用完（上限 {self.max_searches} 次）。"
                "请立即基于上面已经返回的片段作答；"
                "若这些片段不足以回答问题本身，直接说明资料中没有找到相关内容，并指出缺什么。"
            )

        k = max(1, min(int(k), 10))
        hits = self.retriever.search(query, k=k, mode="hybrid")
        if not hits:
            self.searches.append(SearchRecord(query=query, mode="hybrid", top_score=0.0, labels=[]))
            return f"查询 {query!r} 没有命中任何片段，换更具体的术语再试一次。"

        blocks: list[str] = []
        labels: list[str] = []
        for chunk, _score in hits:
            self._counter += 1
            label = f"S{self._counter}"
            labels.append(label)
            self.retrieved[label] = chunk
            blocks.append(f"[{label}] 来源：{chunk.citation}\n{chunk.text}")

        self.searches.append(
            SearchRecord(query=query, mode="hybrid", top_score=hits[0][1], labels=labels)
        )
        return f"查询 {query!r} 命中 {len(hits)} 个片段：\n\n" + "\n\n".join(blocks)

    def ask(self, question: str) -> AnswerResult:
        # 每条问题都从干净的编号空间开始，"本轮检索返回过什么"才有明确定义
        self.retrieved, self.searches, self._counter = {}, [], 0
        run = self.loop.run(question)
        return AnswerResult(
            answer=run.answer,
            citations=extract_citations(run.answer),
            retrieved=dict(self.retrieved),
            searches=list(self.searches),
            steps=run.steps,
            stopped_reason=run.stopped_reason,
            usage=run.usage,
            error=run.error,
        )
