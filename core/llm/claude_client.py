"""Anthropic Claude API client."""

import logging
from typing import Callable, Optional

from core.llm.base import LLMClient, build_async_http_client
from core.llm.prompt_builder import (
    build_system_prompt,
    build_user_message,
    sanitize_history,
)

logger = logging.getLogger(__name__)


class ClaudeClient(LLMClient):
    """LLM client for Anthropic Claude API (supports streaming + history)."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "claude-sonnet-4-5-20250929",
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None

    @property
    def name(self) -> str:
        return f"Claude ({self.model})"

    def is_available(self) -> bool:
        return bool(self.api_key.strip())

    def _get_client(self):
        if self._client is None and self.api_key:
            from anthropic import AsyncAnthropic
            kwargs: dict = {
                "api_key": self.api_key,
                "timeout": 45.0,
                "http_client": build_async_http_client(timeout=45.0),
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = AsyncAnthropic(**kwargs)
        return self._client

    async def warm_up(self) -> None:
        """Pre-establish DNS + TLS keep-alive socket without billing any tokens."""
        client = self._get_client()
        if client is None:
            return
        http_client = getattr(client, "_client", None)
        if http_client is None:
            return
        url = (self.base_url or "https://api.anthropic.com").rstrip("/") + "/"
        try:
            await http_client.head(url, timeout=4.0)
            logger.debug("Warmed up HTTP/TLS pool for Claude")
        except Exception:
            pass

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def generate_answer(
        self,
        question: str,
        profile_text: str,
        language: str = "zh",
        user_message: Optional[str] = None,
        *,
        history: Optional[list[dict[str, str]]] = None,
        job_description: str = "",
        glossary: str = "",
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        client = self._get_client()
        if client is None:
            return "错误：Claude API Key 未配置"

        system_prompt = build_system_prompt(
            profile_text,
            language,
            job_description=job_description,
            glossary=glossary,
        )
        # A pre-built message (merged system audio + microphone text) wins
        # over the default single-question template.
        message = user_message or build_user_message(question)
        messages = sanitize_history(history)
        messages.append({"role": "user", "content": message})

        logger.debug(
            f"[LLM Request] provider=claude model={self.model} "
            f"base_url={self.base_url or '(default)'} max_tokens={self.max_tokens} "
            f"history_msgs={len(messages) - 1} stream={on_chunk is not None}"
        )
        logger.debug(f"[LLM Request] user_message ({len(message)} chars):\n{message}")

        try:
            if on_chunk is not None:
                chunks: list[str] = []
                async with client.messages.stream(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_prompt,
                    messages=messages,
                ) as stream:
                    async for delta in stream.text_stream:
                        if delta:
                            chunks.append(delta)
                            on_chunk(delta)
                text = "".join(chunks)
            else:
                response = await client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system_prompt,
                    messages=messages,
                )
                content = response.content
                if isinstance(content, list):
                    text = "".join(
                        block.text for block in content
                        if hasattr(block, "text")
                    )
                else:
                    text = str(content) if content else ""

            if not text.strip():
                logger.warning("[LLM Response] Empty content from Claude!")
                return (
                    "错误：Claude 返回了空内容。"
                    "请检查模型名称与配额设置。"
                )

            logger.info(f"Claude response ({len(text)} chars): {text[:100]}...")
            return text.strip()

        except Exception as e:
            logger.error(f"[LLM Error] Claude API call failed: {type(e).__name__}: {e}")
            raise
