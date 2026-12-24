"""检索评估：Recall@k + 拒答可行性。

只测"检索"这一层，不调 LLM，所以指标是硬的：

- 可回答题：`gold_quote` 落在哪个块里是客观事实（字符串匹配），
  命中与否没有主观空间，Recall@k 可以直接写进简历。
- 应拒答题：检索本就不该"自信地"返回结果。这里统计它们的 top1 分数
  分布，和可回答题对照，为后面定"分数低于阈值就拒答"提供依据。

用法：
    uv run python eval/run_retrieval_eval.py
    uv run python eval/run_retrieval_eval.py --k 5 10 20
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from docagent.config import load_env  # noqa: E402
from docagent.embeddings import Embedder  # noqa: E402
from docagent.index import INDEX_PATH, Retriever  # noqa: E402

EVAL_PATH = ROOT / "tasks" / "eval_set.json"
REPORT_PATH = ROOT / "reports" / "retrieval_eval.json"


def _normalize(text: str) -> str:
    return "".join(text.split())


def locate_gold(quote: str, chunks) -> list[int]:
    """引文可能出现在多个块里（同一段被切开时），全部算命中。"""
    needle = _normalize(quote)
    found = []
    for index, chunk in enumerate(chunks):
        if needle and needle in _normalize(chunk.text):
            found.append(index)
    return found


def evaluate_mode(retriever, items, query_vectors, mode: str, ks: list[int]) -> dict:
    max_k = max(ks)
    per_item = []
    for item, vector in zip(items, query_vectors):
        hits = retriever.search_ranked(item["query"], vector, k=max_k, mode=mode)
        hit_ids = [chunk.chunk_id for chunk, _ in hits]
        rank = None
        for position, chunk_id in enumerate(hit_ids, 1):
            if chunk_id in item["_gold_ids"]:
                rank = position
                break
        per_item.append(
            {
                "id": item["id"],
                "rank": rank,
                "top1": hit_ids[0] if hit_ids else None,
                "top1_score": hits[0][1] if hits else 0.0,
            }
        )

    total = len(items)
    scores = sorted(row["top1_score"] for row in per_item)
    p05 = scores[max(0, int(0.05 * len(scores)) - 1)] if scores else 0.0
    result = {"mode": mode, "n": total, "top1_mean": round(statistics.mean(scores), 4), "top1_p05": round(p05, 4)}
    for k in ks:
        hit = sum(1 for row in per_item if row["rank"] and row["rank"] <= k)
        result[f"recall@{k}"] = round(hit / total, 4) if total else 0.0
    result["mrr@10"] = round(
        sum(1 / row["rank"] for row in per_item if row["rank"]) / total, 4
    ) if total else 0.0
    result["miss"] = [row["id"] for row in per_item if not row["rank"]]
    return {**result, "per_item": per_item}


def evaluate_unanswerable(retriever, items, query_vectors, mode: str, k: int = 5) -> dict:
    top_scores = []
    for item, vector in zip(items, query_vectors):
        hits = retriever.search_ranked(item["query"], vector, k=k, mode=mode)
        top_scores.append(hits[0][1] if hits else 0.0)
    return {
        "mode": mode,
        "n": len(items),
        "top1_mean": round(statistics.mean(top_scores), 4) if top_scores else 0.0,
        "top1_max": round(max(top_scores), 4) if top_scores else 0.0,
        "top1_scores": [round(value, 4) for value in top_scores],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检索层评估")
    parser.add_argument("--eval", default=str(EVAL_PATH))
    parser.add_argument("--index", default=str(INDEX_PATH))
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--modes", nargs="+", default=["bm25", "dense", "hybrid"])
    parser.add_argument("--out", default=str(REPORT_PATH))
    args = parser.parse_args(argv)

    load_env()
    items = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    retriever = Retriever.from_index(args.index, with_vectors=True, embedder=Embedder())

    answerable = [item for item in items if item.get("type") != "unanswerable"]
    unanswerable = [item for item in items if item.get("type") == "unanswerable"]

    # 引文定位：找不到的题必须修，否则 Recall 分母是虚的
    invalid = []
    for item in answerable:
        gold = locate_gold(item.get("gold_quote", ""), retriever.chunks)
        if not gold:
            invalid.append(item["id"])
        item["_gold_ids"] = {retriever.chunks[index].chunk_id for index in gold}

    print(f"题目总数       : {len(items)}（可回答 {len(answerable)} / 应拒答 {len(unanswerable)}）")
    if invalid:
        print(f"引文定位失败   : {len(invalid)} 条 -> {', '.join(invalid)}")
        print("这些题的 gold_quote 在索引里找不到，先修题再跑指标。")
        return 1
    print("引文定位       : 全部命中 ✓")

    queries = [item["query"] for item in answerable + unanswerable]
    query_vectors = retriever.embedder.embed(queries)
    answer_vectors = query_vectors[: len(answerable)]
    reject_vectors = query_vectors[len(answerable) :]

    report = {"ks": args.ks, "answerable": len(answerable), "unanswerable": len(unanswerable)}
    print("\n=== Recall（可回答题） ===")
    header = "模式".ljust(8) + "".join(f"R@{k}".rjust(9) for k in args.ks) + "MRR@10".rjust(9)
    print(header)
    for mode in args.modes:
        row = evaluate_mode(retriever, answerable, answer_vectors, mode, args.ks)
        report[mode] = {
            "recall": {f"@{k}": row[f"recall@{k}"] for k in args.ks},
            "mrr@10": row["mrr@10"],
            "miss": row["miss"],
            "top1_mean": row["top1_mean"],
            "top1_p05": row["top1_p05"],
        }
        line = mode.ljust(8) + "".join(f"{row[f'recall@{k}']:.1%}".rjust(9) for k in args.ks) + f"{row['mrr@10']:.3f}".rjust(9)
        print(line)

    print("\n=== top1 分数分布：可回答 vs 应拒答（分离度决定拒答阈值能不能用） ===")
    for mode in args.modes:
        stats = evaluate_unanswerable(retriever, unanswerable, reject_vectors, mode)
        answer_row = report[mode]
        report[f"{mode}_reject"] = stats
        print(
            f"{mode.ljust(8)} 可回答 均值 {answer_row['top1_mean']:.3f} / P05 {answer_row['top1_p05']:.3f}"
            f"   应拒答 均值 {stats['top1_mean']:.3f} / 最大 {stats['top1_max']:.3f}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
