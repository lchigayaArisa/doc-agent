"""向量落盘 + 暴力检索。

755 个块 × 1024 维，用 Python 直接算内积约 0.1 秒，
这个规模上引入向量库只会增加调试成本。等块数上到几万再换 FAISS/pgvector——
`search_dense` 是一个函数，替换它不影响上层。

存盘用 `array('f')` 的裸二进制：比 JSON 小 5 倍，读写都不用解析。
向量在建索引时就归一化，检索时内积即余弦相似度。
"""

from __future__ import annotations

import json
import math
from array import array
from pathlib import Path

VECTORS_PATH = Path("data/index/vectors.bin")
VECTORS_META_PATH = Path("data/index/vectors.meta.json")


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def save_vectors(
    vectors: list[list[float]],
    meta: dict,
    path: Path | str = VECTORS_PATH,
    meta_path: Path | str = VECTORS_META_PATH,
) -> None:
    if not vectors:
        raise ValueError("没有向量可写")
    normalized = [normalize(vector) for vector in vectors]
    flat = array("f")
    for vector in normalized:
        flat.extend(vector)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as handle:
        flat.tofile(handle)

    payload = {
        **meta,
        "count": len(normalized),
        "dim": len(normalized[0]),
    }
    Path(meta_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vectors(
    path: Path | str = VECTORS_PATH,
    meta_path: Path | str = VECTORS_META_PATH,
) -> tuple[list[list[float]], dict]:
    vector_path, info_path = Path(path), Path(meta_path)
    if not vector_path.is_file() or not info_path.is_file():
        raise FileNotFoundError("向量索引不存在，先跑 `doc-agent embed`")
    meta = json.loads(info_path.read_text(encoding="utf-8"))
    flat = array("f")
    with vector_path.open("rb") as handle:
        flat.frombytes(handle.read())
    dim = meta["dim"]
    count = meta["count"]
    vectors = [list(flat[index * dim : (index + 1) * dim]) for index in range(count)]
    return vectors, meta


def search_dense(query_vector: list[float], vectors: list[list[float]], k: int = 5) -> list[tuple[int, float]]:
    query = normalize(query_vector)
    scored = []
    for index, vector in enumerate(vectors):
        score = sum(a * b for a, b in zip(query, vector))
        scored.append((index, score))
    scored.sort(key=lambda item: -item[1])
    return scored[:k]
