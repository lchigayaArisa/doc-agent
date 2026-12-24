"""向量嵌入：走 OpenAI 兼容的 `/embeddings` 接口（默认硅基流动的 bge-m3）。

用 stdlib 的 urllib 而不是 SDK：
这个项目只需要一个 POST，多一个依赖就多一份版本冲突的风险；
真正需要流式、重试、异步的时候再换 SDK。

批量请求 + 有限重试：一次 32 条，失败退避 1.5s/3s。
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

BATCH_SIZE = 32
DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
DEFAULT_MODEL = "BAAI/bge-m3"


class Embedder:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("EMBED_API_KEY", "")
        self.base_url = (base_url or os.getenv("EMBED_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.getenv("EMBED_MODEL") or DEFAULT_MODEL
        if not self.api_key:
            raise RuntimeError("缺少 EMBED_API_KEY：把 .env.example 复制成 .env 并填入")

    def embed(self, texts: list[str], retries: int = 3) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start : start + BATCH_SIZE]
            vectors.extend(self._embed_batch(batch, retries))
        return vectors

    def _embed_batch(self, batch: list[str], retries: int) -> list[list[float]]:
        payload = {"model": self.model, "input": batch, "encoding_format": "float"}
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                data = self._post(payload)
                items = sorted(data["data"], key=lambda item: item.get("index", 0))
                return [item["embedding"] for item in items]
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"嵌入请求失败：{last_error}") from last_error

    def _post(self, payload: dict) -> dict:
        request = urllib.request.Request(
            url=f"{self.base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
