"""Lightweight API connectivity testers for the Settings dialog.

Designed to be zero-cost / minimal-cost: checks the provider's free metadata
endpoint (``/models``) first so clicking "测试连接" validates credentials and
endpoint reachability without billing tokens whenever possible.
"""

from __future__ import annotations

import time
from typing import Tuple


def test_llm_connection(
    provider: str,
    api_key: str,
    model: str,
    base_url: str = "",
) -> Tuple[bool, str]:
    """Verify LLM API credentials and endpoint reachability synchronously.

    Intended to be called from a background worker thread triggered explicitly
    by the user clicking "测试连接" in Settings.

    Returns:
        ``(ok, message)`` describing the outcome and round-trip latency.
    """
    api_key = (api_key or "").strip()
    model = (model or "").strip()
    base_url = (base_url or "").strip()

    if not api_key:
        return False, "请先填写 API Key"
    if not model:
        return False, "请先填写模型名称"

    started = time.perf_counter()
    try:
        if provider == "claude":
            from anthropic import Anthropic

            kwargs: dict = {"api_key": api_key, "timeout": 12.0}
            if base_url:
                kwargs["base_url"] = base_url
            client = Anthropic(**kwargs)
            try:
                try:
                    # Free metadata endpoint (0 tokens billed)
                    client.models.list(limit=1)
                except Exception as list_err:
                    # Some third-party relays omit /v1/models; fall back to 1-token ping
                    status_code = getattr(list_err, "status_code", None)
                    if status_code in (401, 403):
                        raise
                    client.messages.create(
                        model=model,
                        max_tokens=1,
                        messages=[{"role": "user", "content": "hi"}],
                    )
            finally:
                client.close()
        else:
            from openai import OpenAI

            kwargs = {"api_key": api_key, "timeout": 12.0}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
            try:
                try:
                    # Free metadata endpoint (0 tokens billed)
                    client.models.list()
                except Exception as list_err:
                    status_code = getattr(list_err, "status_code", None)
                    if status_code in (401, 403):
                        raise
                    client.chat.completions.create(
                        model=model,
                        max_tokens=1,
                        messages=[{"role": "user", "content": "hi"}],
                    )
            finally:
                client.close()

        ms = int((time.perf_counter() - started) * 1000)
        return True, f"✓ 连接成功 ({ms} ms)"
    except Exception as exc:  # noqa: BLE001
        return False, f"✗ 连接失败: {type(exc).__name__}: {exc}"


def test_cloud_stt_connection(
    api_key: str,
    base_url: str = "",
) -> Tuple[bool, str]:
    """Verify OpenAI-compatible Cloud STT credentials (free /models check)."""
    api_key = (api_key or "").strip()
    base_url = (base_url or "").strip()

    if not api_key:
        return False, "请先填写云端 STT API Key"

    started = time.perf_counter()
    try:
        from openai import OpenAI

        kwargs: dict = {"api_key": api_key, "timeout": 12.0}
        if base_url:
            kwargs["base_url"] = base_url
        client = OpenAI(**kwargs)
        try:
            client.models.list()
        finally:
            client.close()

        ms = int((time.perf_counter() - started) * 1000)
        return True, f"✓ 云端 STT 连接成功 ({ms} ms)"
    except Exception as exc:  # noqa: BLE001
        return False, f"✗ 云端 STT 连接失败: {type(exc).__name__}: {exc}"
