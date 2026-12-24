"""极简 .env 读取。

只做一件事：把 `KEY=VALUE` 读进 os.environ（已存在的变量不覆盖）。
不引 python-dotenv 是为了让这个项目保持零运行时依赖——
等真的需要多环境配置时再换。
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
