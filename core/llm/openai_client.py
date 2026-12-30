"""OpenAI API client (also used for Gemini, DeepSeek, custom providers)."""

import logging
from typing import Callable, Optional

from core.llm.base import LLMClient, build_async_http_client
from core.llm.prompt_builder import (
    build_system_prompt,
    build_user_message,
    sanitize_history,
)

logger = logging.getLogger(__name__)


class OpenAIClient(LLMClient):
    """LLM client for OpenAI-compatible APIs (OpenAI, Gemini, DeepSeek, Custom)."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "gpt-4o",
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        extra_body: dict | None = None,
        provider_label: str = "OpenAI",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.strip()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.extra_body = extra_body  # Provider-specific extra params
        self.provider_label = provider_label or "OpenAI"
        self._client = None

    @property
    def name(self) -> str:
        return f"{self.provider_label} ({self.model})"

    def is_available(self) -> bool:
        return bool(self.api_key.strip())

    def _get_client(self):
        if self._client is None and self.api_key:
            from openai import AsyncOpenAI
            kwargs: dict = {
                "api_key": self.api_key,
                "timeout": 45.0,
                "http_client": build_async_http_client(timeout=45.0),
            }
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self._client = AsyncOpenAI(**kwargs)
        return self._client

    async def warm_up(self) -> None:
        """Pre-establish DNS + TLS keep-alive socket without billing any tokens."""
        client = self._get_client()
        if client is None:
            return
        http_client = getattr(client, "_client", None)
        if http_client is None:
            return
        url = (self.base_url or "https://api.openai.com/v1").rstrip("/") + "/"
        try:
            await http_client.head(url, timeout=4.0)
            logger.debug(f"Warmed up HTTP/TLS pool for {self.provider_label}")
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
            return f"错误：{self.provider_label} API Key 未配置"

        system_prompt = build_system_prompt(
            profile_text,
            language,
            job_description=job_description,
            glossary=glossary,
        )
        # A pre-built message (merged system audio + microphone text) wins
        # over the default single-question template.
        message = user_message or build_user_message(question)

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
        ]
        messages.extend(sanitize_history(history))
        messages.append({"role": "user", "content": message})

        logger.debug(
            f"[LLM Request] provider={self.provider_label} model={self.model} "
            f"base_url={self.base_url or '(default)'} max_tokens={self.max_tokens} "
            f"history_msgs={len(messages) - 2} stream={on_chunk is not None}"
        )
        logger.debug(f"[LLM Request] user_message ({len(message)} chars):\n{message}")

        try:
            create_kwargs: dict = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": messages,
            }
            if self.extra_body:
                create_kwargs["extra_body"] = self.extra_body
                logger.debug(f"[LLM Request] extra_body={self.extra_body}")

            if on_chunk is not None:
                create_kwargs["stream"] = True
                chunks: list[str] = []
                reasoning_chunks: list[str] = []
                finish_reason = "unknown"
                stream = await client.chat.completions.create(**create_kwargs)
                async for event in stream:
                    if not event.choices:
                        continue
                    choice = event.choices[0]
                    if getattr(choice, "finish_reason", None):
                        finish_reason = choice.finish_reason
                    delta = getattr(choice, "delta", None)
                    if delta is None:
                        continue
                    piece = getattr(delta, "content", None) or getattr(delta, "text", None)
                    if piece:
                        chunks.append(piece)
                        on_chunk(piece)
                    else:
                        r_piece = getattr(delta, "reasoning_content", None)
                        if r_piece:
                            reasoning_chunks.append(r_piece)

                content = "".join(chunks)
                if not content.strip() and reasoning_chunks:
                    content = "".join(reasoning_chunks)
                    on_chunk(content)
            else:
                response = await client.chat.completions.create(**create_kwargs)
                choice = response.choices[0] if response.choices else None
                if choice is None:
                    logger.warning("[LLM Response] No choices in response — empty result")
                    return (
                        "错误：API 返回了空的 choices 列表。"
                        "请检查 app.log 获取详情。"
                    )

                finish_reason = getattr(choice, "finish_reason", "unknown")
                resp_msg = choice.message
                content = None
                if resp_msg:
                    content = (
                        getattr(resp_msg, "content", None)
                        or getattr(resp_msg, "reasoning_content", None)
                        or getattr(resp_msg, "text", None)
                    )

            logger.debug(
                f"[LLM Response] finish_reason={finish_reason} "
                f"content_len={len(content) if content else 0}"
            )

            if content is None or not content.strip():
                logger.warning(
                    f"[LLM Response] Empty content! finish_reason={finish_reason}."
                )
                return (
                    f"错误：API 返回了空内容 (finish_reason={finish_reason})。"
                    "请检查模型名称与配额设置。"
                )

            logger.info(
                f"{self.provider_label} response ({len(content)} chars): {content[:100]}..."
            )
            return content.strip()

        except Exception as e:
            logger.error(
                f"[LLM Error] {self.provider_label} API call failed: "
                f"{type(e).__name__}: {e}"
            )
            raise
