from __future__ import annotations

import os
import threading
from pathlib import Path

from dotenv import set_key


ENV_PATH = Path(
    os.getenv("INTERVIEW_ASSISTANT_ENV_PATH", "").strip()
    or Path(__file__).resolve().parent.parent / ".env"
)
_WRITE_LOCK = threading.RLock()


def save_env_values(values: dict[str, str], env_path: str | Path = ENV_PATH) -> None:
    """Persist ordinary connection settings to a dotenv file."""
    path = Path(env_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)

    with _WRITE_LOCK:
        for key, raw_value in values.items():
            value = str(raw_value).strip()
            set_key(str(path), key, value, quote_mode="auto")
            os.environ[key] = value
