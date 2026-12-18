"""The one place that talks to the chat model (Groq).

Everything above this module (query rewriting, answer generation) works with
plain `messages` lists and strings, so the provider can be swapped by editing
this file alone, and tests inject a fake `complete` function instead of
calling the network.

Why Groq: it serves open models (gpt-oss, Qwen) behind an OpenAI-style API
with very low latency, which matters for a chat UI that streams tokens, and
its free tier is enough for a personal assistant.

Two models are used:
  - DEFAULT_MODEL answers questions (quality matters, ~1-2 s to first token).
  - FAST_MODEL rewrites follow-up questions (a short, mechanical task where a
    small model is as good and several times cheaper).
Both can be overridden with GROQ_MODEL / GROQ_FAST_MODEL.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Iterator, Sequence

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")

# gpt-oss models "think" before replying, and that hidden reasoning is billed
# against max_tokens. On a 120-token budget the rewriter spent everything on
# reasoning and returned an empty string. Low effort keeps replies fast and
# cheap; grounded answering and rewriting do not need deep deliberation.
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")
_REASONING_MODELS = ("openai/gpt-oss",)

Message = dict[str, str]                       # {"role": "system"|"user"|"assistant", "content": ...}
Complete = Callable[..., str]                  # (messages, **options) -> full reply text
Stream = Callable[..., Iterator[str]]          # (messages, **options) -> text pieces as they arrive

_SECRETS = Path(__file__).resolve().parent.parent / ".streamlit" / "secrets.toml"


def find_api_key(secrets_path: Path = _SECRETS) -> str | None:
    """GROQ_API_KEY from the environment (.env is loaded above), else from the
    Streamlit secrets file the old app used, so one key works for both."""
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    if secrets_path.exists():
        m = re.search(r'^\s*GROQ_API_KEY\s*=\s*"?([^"\n]+?)"?\s*$', secrets_path.read_text(), re.M)
        if m:
            return m.group(1)
    return None


class LLM:
    """A chat model with `complete` (whole reply) and `stream` (pieces).

    complete / stream: optional replacements used by tests. If only `complete`
    is given, `stream` yields its result in one piece, so code written for
    streaming can be tested without a streaming fake.
    """

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 complete: Complete | None = None, stream: Stream | None = None):
        self.model = model or DEFAULT_MODEL
        self._api_key = api_key
        self._complete = complete
        self._stream = stream
        self._client = None

    def with_model(self, model: str) -> "LLM":
        """Same credentials and fakes, different model (used for the rewriter)."""
        return LLM(model=model, api_key=self._api_key, complete=self._complete, stream=self._stream)

    # -- the real client -----------------------------------------------------

    def _groq(self):
        if self._client is None:
            from groq import Groq   # deferred: tests never import the SDK

            key = self._api_key or find_api_key()
            if not key:
                raise RuntimeError("GROQ_API_KEY is not set (add it to .env)")
            self._client = Groq(api_key=key)
        return self._client

    def _options(self, temperature: float, max_tokens: int | None) -> dict:
        opts = {"model": self.model, "temperature": temperature}
        if max_tokens:
            opts["max_tokens"] = max_tokens
        if self.model.startswith(_REASONING_MODELS):
            opts["reasoning_effort"] = REASONING_EFFORT
        return opts

    # -- public API ------------------------------------------------------------

    def complete(self, messages: Sequence[Message], *, temperature: float = 0.0,
                 max_tokens: int | None = None) -> str:
        if self._complete is not None:
            return self._complete(list(messages), temperature=temperature, max_tokens=max_tokens)
        resp = self._groq().chat.completions.create(
            messages=list(messages), **self._options(temperature, max_tokens))
        return (resp.choices[0].message.content or "").strip()

    def stream(self, messages: Sequence[Message], *, temperature: float = 0.0,
               max_tokens: int | None = None) -> Iterator[str]:
        if self._stream is not None:
            yield from self._stream(list(messages), temperature=temperature, max_tokens=max_tokens)
            return
        if self._complete is not None:
            yield self._complete(list(messages), temperature=temperature, max_tokens=max_tokens)
            return
        resp = self._groq().chat.completions.create(
            messages=list(messages), stream=True, **self._options(temperature, max_tokens))
        for event in resp:
            delta = event.choices[0].delta.content if event.choices else None
            if delta:
                yield delta
