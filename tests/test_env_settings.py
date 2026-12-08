from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import call, patch

from interview_assistant.env_settings import save_env_values


def test_save_env_values_treats_keys_and_urls_as_ordinary_settings() -> None:
    env_path = Path(".test-env-settings")
    values = {
        "DEEPSEEK_API_KEY": "sk-test-deepseek",
        "DEEPSEEK_BASE_URL": "https://example.test/v1",
        "BAILIAN_API_KEY": "sk-test-bailian",
    }

    previous = {key: os.environ.get(key) for key in values}
    try:
        with (
            patch.object(Path, "mkdir"),
            patch.object(Path, "touch"),
            patch("interview_assistant.env_settings.set_key") as set_key,
        ):
            save_env_values(values, env_path)

        assert set_key.call_args_list == [
            call(str(env_path), key, value, quote_mode="auto")
            for key, value in values.items()
        ]
        for key, value in values.items():
            assert os.environ[key] == value
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
