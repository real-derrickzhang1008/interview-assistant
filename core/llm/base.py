"""LLM client abstraction and shared async HTTP transport helpers."""

from abc import ABC, abstractmethod
import logging
import urllib.request
from typing import Callable, Optional

import httpx

logger = logging.getLogger(__name__)


def build_async_http_client(
    timeout: float = 45.0, *, prefer_ipv4: bool = True
) -> httpx.AsyncClient:
    """Create an ``httpx.AsyncClient`` resilient to broken Windows IPv6 routes.

    On many Windows networks ``anyio`` Happy Eyeballs connects to an IPv6
    endpoint whose TLS handshake is immediately reset (``BrokenResourceError``),
    causing ``APIConnectionError: Connection error.`` even though IPv4 works.
    When no system/env proxy is configured and ``prefer_ipv4`` is True, bind
    the transport to ``0.0.0.0`` so direct connections cleanly use IPv4.
    """
    if prefer_ipv4 and not urllib.request.getproxies():
        return httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(local_address="0.0.0.0"),
            timeout=timeout,
        )
    return httpx.AsyncClient(timeout=timeout)


class LLMClient(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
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
        """Generate an interview answer (optionally streaming token chunks).

        Args:
            question: The interview question.
            profile_text: Formatted user profile text.
            language: Target language for the answer.
            user_message: Optional pre-built user message. When given it is
                sent verbatim instead of the default single-question template
                (used to merge system audio and microphone text into one
                request).
            history: Optional alternating user/assistant turns from earlier in
                the current interview.
            job_description: Optional target company / job description (JD).
            on_chunk: Optional callback invoked incrementally as text arrives.

        Returns:
            Full generated answer text.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if client is configured and ready."""
        ...

    async def warm_up(self) -> None:
        """Pre-establish DNS/TLS connection pool (zero tokens, zero cost)."""
        return None

    async def close(self) -> None:
        """Release underlying HTTP resources (optional)."""
        return None


class LLMRouter:
    """Routes LLM requests to the configured provider."""

    def __init__(self) -> None:
        self._clients: dict[str, LLMClient] = {}
        self._active: str = ""
        self._glossary: str = ""

    def set_glossary(self, glossary: str) -> None:
        """Set default domain glossary forwarded to LLM clients."""
        self._glossary = (glossary or "").strip()

    def register(self, key: str, client: LLMClient) -> None:
        """Register an LLM client."""
        self._clients[key] = client

    def set_active(self, key: str) -> None:
        """Set the active client by key."""
        self._active = key

    @property
    def active_key(self) -> str:
        return self._active

    @property
    def active_name(self) -> str:
        client = self._active_client
        return client.name if client else "none"

    @property
    def _active_client(self) -> Optional[LLMClient]:
        return self._clients.get(self._active)

    async def generate_answer(
        self,
        question: str,
        profile_text: str,
        language: str = "zh",
        user_message: Optional[str] = None,
    ) -> str:
        """Generate an answer using the active client (legacy 4-arg signature)."""
        return await self.generate_answer_ex(
            question, profile_text, language, user_message
        )

    async def generate_answer_ex(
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
        """Generate an answer with streaming, multi-turn history, JD, and glossary."""
        # Respect test monkeypatches of router.generate_answer
        if "generate_answer" in self.__dict__:
            return await self.generate_answer(
                question, profile_text, language, user_message
            )

        client = self._active_client
        if client is None:
            logger.error(f"No LLM client registered for '{self._active}'")
            return "错误：未配置 LLM 客户端"

        if not client.is_available():
            logger.error(f"LLM client '{client.name}' is not available")
            return "错误：LLM 客户端未配置 API Key"

        eff_glossary = glossary if glossary else self._glossary
        try:
            try:
                return await client.generate_answer(
                    question,
                    profile_text,
                    language,
                    user_message,
                    history=history,
                    job_description=job_description,
                    glossary=eff_glossary,
                    on_chunk=on_chunk,
                )
            except TypeError:
                return await client.generate_answer(
                    question,
                    profile_text,
                    language,
                    user_message,
                    history=history,
                    job_description=job_description,
                    on_chunk=on_chunk,
                )
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return f"生成回答失败: {e}"

    async def warm_up(self) -> None:
        """Warm up TLS/HTTP connection for the active LLM client (no tokens billed)."""
        client = self._active_client
        if client is not None and client.is_available():
            try:
                await client.warm_up()
            except Exception as e:
                logger.debug(f"LLM warm-up skipped: {e}")

    async def close_all(self) -> None:
        """Close all registered async clients cleanly."""
        for client in self._clients.values():
            try:
                await client.close()
            except Exception as e:
                logger.debug(f"Error closing LLM client '{client.name}': {e}")
