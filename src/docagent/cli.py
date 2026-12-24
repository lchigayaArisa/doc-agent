"""命令行入口：建索引 / 建向量 / 检索 / 提问。

    doc-agent ingest data/book.txt
    doc-agent embed
    doc-agent search "混合检索为什么比单路好" -k 3 --mode hybrid
    doc-agent ask "工具是怎么注册的"
"""

from __future__ import annotations

import argparse
import sys

from .chunker import TARGET_CHARS
from .config import load_env
from .embeddings import BATCH_SIZE, Embedder
from .index import INDEX_PATH, Retriever, build_index, load_chunks
from .vectors import VECTORS_PATH, save_vectors


def _cmd_ingest(args: argparse.Namespace) -> int:
    chunks, stats = build_index(args.paths, out=args.out, target=args.target)
    print(f"语料文件    : {stats['sources']}")
    print(f"切出块数    : {stats['chunks']}")
    print(f"平均块长    : {stats['avg_chars']} 字符（目标 {args.target}）")
    print(f"最长块      : {stats['max_chars']} 字符")
    print(f"章节数      : {stats['sections']}")
    print(f"索引已写入  : {args.out}")
    if chunks:
        head = chunks[0]
        print("\n第一个块长这样：")
        print(f"  {head.citation}（第 {head.line} 行起）")
        print("  " + head.text[:160].replace("\n", " "))
    return 0


def _cmd_embed(args: argparse.Namespace) -> int:
    load_env()
    chunks = load_chunks(args.index)
    if not chunks:
        print("索引是空的，先跑 ingest")
        return 1
    embedder = Embedder()
    print(f"模型 {embedder.model} / 块数 {len(chunks)} / 每批 {BATCH_SIZE} 条")
    vectors = embedder.embed([chunk.text for chunk in chunks])
    save_vectors(vectors, {"model": embedder.model, "index": str(args.index)})
    print(f"向量已写入 {VECTORS_PATH}（{len(vectors)} 条 × {len(vectors[0])} 维）")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    load_env()
    embedder = Embedder() if args.mode in {"dense", "hybrid"} else None
    retriever = Retriever.from_index(
        args.index,
        with_vectors=args.mode in {"dense", "hybrid"},
        embedder=embedder,
    )
    hits = retriever.search(args.query, k=args.k, mode=args.mode)
    if not hits:
        print(f"没有命中任何块：{args.query!r}")
        return 1
    print(f"查询：{args.query}（模式 {args.mode}，块总数 {len(retriever.chunks)}）\n")
    for rank, (chunk, score) in enumerate(hits, 1):
        snippet = chunk.text[:110].replace("\n", " ")
        print(f"[{rank}] score={score:.3f}  {chunk.citation}")
        print(f"    {snippet}…")
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    # 只有 ask 需要 Agent 运行时，ingest/embed/search 保持零大依赖
    from .agent import DEFAULT_K, TRACE_PATH, DocAgent

    load_env()
    retriever = Retriever.from_index(args.index, with_vectors=True, embedder=Embedder())
    agent = DocAgent(
        retriever,
        max_steps=args.max_steps,
        max_searches=args.max_searches,
        trace_path=None if args.no_trace else TRACE_PATH,
        verbose=args.verbose,
    )
    result = agent.ask(args.question)

    print(result.answer)

    print("\n--- 审计 ---")
    print(f"检索次数      : {len(result.searches)}（默认每轮取 {DEFAULT_K} 条）")
    for index, record in enumerate(result.searches, 1):
        print(f"  [{index}] {record.query}")
    print(f"引用片段      : {len(result.citations)} 个")
    for label in result.citations:
        chunk = result.retrieved.get(label)
        if chunk is None:
            print(f"  {label}: 本轮检索没有这个编号，属于编造引用")
        else:
            print(f"  {label}: {chunk.citation}")
    if result.fabricated:
        print(f"编造引用      : {', '.join(result.fabricated)}")
    if result.refused:
        print("判定结果      : 拒答（资料中没有相关内容）")
    print(f"步数 / tokens : {result.steps} / {result.usage.total_tokens}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="doc-agent", description="垂直知识库检索助手")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="把语料切成块并建索引")
    ingest.add_argument("paths", nargs="+", help="语料文件或目录（.md / .txt）")
    ingest.add_argument("--out", default=str(INDEX_PATH))
    ingest.add_argument("--target", type=int, default=TARGET_CHARS, help="每块目标字符数")
    ingest.set_defaults(func=_cmd_ingest)

    embed = sub.add_parser("embed", help="为所有块计算向量并落盘")
    embed.add_argument("--index", default=str(INDEX_PATH))
    embed.set_defaults(func=_cmd_embed)

    search = sub.add_parser("search", help="在索引里检索")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    search.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    search.add_argument("--index", default=str(INDEX_PATH))
    search.set_defaults(func=_cmd_search)

    ask = sub.add_parser("ask", help="让 Agent 检索后回答问题（带引用与拒答）")
    ask.add_argument("question")
    ask.add_argument("--index", default=str(INDEX_PATH))
    ask.add_argument("--max-steps", type=int, default=8)
    ask.add_argument("--max-searches", type=int, default=6, help="单题检索预算")
    ask.add_argument("--no-trace", action="store_true", help="不写 reports/agent_trace.jsonl")
    ask.add_argument("-v", "--verbose", action="store_true", help="把工具调用打到 stderr")
    ask.set_defaults(func=_cmd_ask)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
