"""答案层评估：50 题全跑，量化"引用"和"拒答"这两个约束有没有真的生效。

只统计客观可核验的量，不打主观分：

- 引用未编造率：模型引用的编号里，能在本轮检索记录里找到的比例。
  分母是全部引用，一次编造就扣分——这是"强制引用"生效的硬证据。
  人的肉眼看不出一条引用是不是真的来自刚才那次检索，机器可以。
- 引用命中率（可答）：至少一个引用指向 `gold_quote` 所在块的比例。
  上限就是检索 Recall@5（95%），差距说明问题出在"生成没用上正确答案"。
- 拒答率（应拒答 10 题）/ 误拒率（可答 40 题）：验证"证据不足拒答"没有变成"什么都拒"。
- 平均检索次数 / 步数 / tokens：查询改写要花多少额外成本。

用法：
    uv run python eval/run_answer_eval.py
    uv run python eval/run_answer_eval.py --limit 5
    uv run python eval/run_answer_eval.py --ids q01 q41
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from docagent.agent import DocAgent  # noqa: E402
from docagent.config import load_env  # noqa: E402
from docagent.embeddings import Embedder  # noqa: E402
from docagent.index import INDEX_PATH, Retriever  # noqa: E402
from run_retrieval_eval import locate_gold  # noqa: E402

EVAL_PATH = ROOT / "tasks" / "eval_set.json"
REPORT_PATH = ROOT / "reports" / "answer_eval.json"
TRACE_PATH = ROOT / "reports" / "answer_eval_trace.jsonl"


def _pct(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator:.1%}" if denominator else "n/a"


def evaluate(args: argparse.Namespace) -> int:
    items = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    if args.ids:
        wanted = set(args.ids)
        items = [item for item in items if item["id"] in wanted]
    if args.limit:
        items = items[: args.limit]

    retriever = Retriever.from_index(args.index, with_vectors=True, embedder=Embedder())
    agent = DocAgent(
        retriever,
        max_steps=args.max_steps,
        max_searches=args.max_searches,
        trace_path=None if args.no_trace else TRACE_PATH,
    )

    records = []
    for index, item in enumerate(items, 1):
        answerable = item.get("type") != "unanswerable"
        gold_ids: set[str] = set()
        if answerable:
            gold_ids = {
                retriever.chunks[position].chunk_id
                for position in locate_gold(item.get("gold_quote", ""), retriever.chunks)
            }
        result = agent.ask(item["query"])
        cited = {chunk.chunk_id for chunk in result.cited_chunks}
        record = {
            "id": item["id"],
            "type": "answerable" if answerable else "unanswerable",
            "query": item["query"],
            "refused": result.refused,
            "citations": result.citations,
            "fabricated": result.fabricated,
            "cited_sources": [chunk.citation for chunk in result.cited_chunks],
            "gold_hit": bool(cited & gold_ids) if answerable else None,
            "retrieved_chunks": len(result.retrieved),
            "searches": [search.query for search in result.searches],
            "steps": result.steps,
            "tokens": result.usage.total_tokens,
            "stopped_reason": result.stopped_reason,
            "answer": result.answer,
        }
        records.append(record)
        print(
            f"[{index}/{len(items)}] {record['id']:<4} 拒答={int(record['refused'])} "
            f"引用={len(record['citations'])} 编造={len(record['fabricated'])} "
            f"gold命中={record['gold_hit']} 检索={len(record['searches'])}次 "
            f"{record['tokens']}tok {record['stopped_reason']}",
            file=sys.stderr,
            flush=True,
        )

    answerable = [row for row in records if row["type"] == "answerable"]
    unanswerable = [row for row in records if row["type"] == "unanswerable"]

    citations_total = sum(len(row["citations"]) for row in records)
    fabricated_total = sum(len(row["fabricated"]) for row in records)
    zero_citation = [row["id"] for row in records if not row["citations"]]
    gold_hit = [row for row in answerable if row["gold_hit"]]
    false_refuse = [row["id"] for row in answerable if row["refused"]]
    refused = [row for row in unanswerable if row["refused"]]

    report = {
        "n": len(records),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "citations_total": citations_total,
        "fabricated_total": fabricated_total,
        "fabrication_rate": round(fabricated_total / citations_total, 4) if citations_total else None,
        "zero_citation_ids": zero_citation,
        "gold_hit_rate": round(len(gold_hit) / len(answerable), 4) if answerable else None,
        "gold_miss_ids": [row["id"] for row in answerable if not row["gold_hit"]],
        "refuse_rate": round(len(refused) / len(unanswerable), 4) if unanswerable else None,
        "refuse_ids": [row["id"] for row in refused],
        "false_refuse_rate": round(len(false_refuse) / len(answerable), 4) if answerable else None,
        "false_refuse_ids": false_refuse,
        "avg_steps": round(statistics.mean(row["steps"] for row in records), 2),
        "avg_searches": round(statistics.mean(len(row["searches"]) for row in records), 2),
        "avg_tokens": round(statistics.mean(row["tokens"] for row in records)),
        "total_tokens": sum(row["tokens"] for row in records),
        "items": records,
    }

    print("\n=== 答案层指标 ===")
    print(f"题目            : {len(records)}（可答 {len(answerable)} / 应拒答 {len(unanswerable)}）")
    print(
        f"引用未编造率    : {_pct(citations_total - fabricated_total, citations_total)}"
        f"（共 {citations_total} 条引用，编造 {fabricated_total} 条）"
    )
    print(f"引用命中率      : {_pct(len(gold_hit), len(answerable))}（至少一条引用落在 gold 块的题数）")
    print(f"零引用答案      : {len(zero_citation)} 条" + (f" -> {', '.join(zero_citation)}" if zero_citation else ""))
    print(f"拒答率          : {_pct(len(refused), len(unanswerable))}（应拒答 {len(unanswerable)} 题）")
    print(f"误拒率          : {_pct(len(false_refuse), len(answerable))}（可答 {len(answerable)} 题）")
    print(
        f"成本            : 平均 {report['avg_steps']} 步 / {report['avg_searches']} 次检索 / "
        f"{report['avg_tokens']} tokens，合计 {report['total_tokens']} tokens"
    )

    if report["gold_miss_ids"]:
        missed = [row for row in answerable if not row["gold_hit"]]
        refused_and_missed = [row["id"] for row in missed if row["refused"]]
        no_citation_missed = [row["id"] for row in missed if not row["citations"] and not row["refused"]]
        cited_elsewhere = [
            row["id"] for row in missed if row["citations"] and not row["refused"]
        ]
        print("\n=== 引用未命中 gold 的归因 ===")
        print(f"被误拒              : {len(refused_and_missed)} 条 -> {', '.join(refused_and_missed) or '无'}")
        print(f"零引用也没拒答      : {len(no_citation_missed)} 条 -> {', '.join(no_citation_missed) or '无'}")
        print(f"引用了别的片段      : {len(cited_elsewhere)} 条 -> {', '.join(cited_elsewhere) or '无'}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="答案层评估（引用 + 拒答）")
    parser.add_argument("--eval", default=str(EVAL_PATH))
    parser.add_argument("--index", default=str(INDEX_PATH))
    parser.add_argument("--out", default=str(REPORT_PATH))
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 题，调试用")
    parser.add_argument("--ids", nargs="+", default=None, help="只跑指定题号")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--max-searches", type=int, default=6, help="单题检索预算")
    parser.add_argument("--no-trace", action="store_true")
    args = parser.parse_args(argv)

    load_env()
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
