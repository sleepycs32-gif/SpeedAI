"""Local inference engine for GGUF models.

The llama-cpp-python import is intentionally lazy. This keeps commands such as
``speedai --help`` useful even when the optional inference package is not yet
installed, and makes the future desktop UI easier to test.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Iterator

DEFAULT_MAX_TOKENS = 1536


@dataclass(frozen=True)
class GenerationStats:
    """Timing information collected during one generation."""

    prompt_tokens: int
    completion_tokens: int
    time_to_first_token: float | None
    total_seconds: float

    @property
    def tokens_per_second(self) -> float:
        if self.total_seconds <= 0:
            return 0.0
        return self.completion_tokens / self.total_seconds


class LocalEngine:
    """A single warm llama.cpp model instance.

    The model is loaded on first use and retained until ``close`` is called.
    That avoids the biggest avoidable latency in a chat application: reloading
    the model for every message.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        context_size: int = 4096,
        gpu_layers: int = -1,
        threads: int | None = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        self.context_size = context_size
        self.gpu_layers = gpu_layers
        self.threads = threads
        self._model = None
        self._stop_event = Event()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model once, with a helpful error for missing setup."""

        if self._model is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "Local inference is not installed. Run: "
                "python -m pip install llama-cpp-python"
            ) from exc

        kwargs = {
            "model_path": str(self.model_path),
            "n_ctx": self.context_size,
            "n_gpu_layers": self.gpu_layers,
            "verbose": False,
        }
        if self.threads is not None:
            kwargs["n_threads"] = self.threads
        self._model = Llama(**kwargs)

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], dict[str, float | int | None]]:
        """Stream a single-turn prompt."""

        return self.stream_chat(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], dict[str, float | int | None]]:
        """Return a streaming iterator and a mutable timing record.

        Timing is updated as the iterator is consumed, which lets the CLI and
        desktop UI render text immediately while retaining benchmark data.
        """

        self.load()
        assert self._model is not None

        messages = self._fit_context(messages, max_tokens=max_tokens)
        self._stop_event.clear()
        started = perf_counter()
        metrics: dict[str, float | int | None] = {
            "time_to_first_token": None,
            "total_seconds": None,
            "completion_tokens": 0,
            "context_messages": len(messages),
        }

        def generate() -> Iterator[str]:
            first_token_at: float | None = None
            if hasattr(self._model, "create_chat_completion"):
                chunks = self._model.create_chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=True,
                )
            else:
                chunks = self._model(
                    messages[-1]["content"],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=True,
                )

            for chunk in chunks:
                if self._stop_event.is_set():
                    break
                choice = chunk["choices"][0]
                delta = choice.get("delta", {})
                text = delta.get("content", "") or choice.get("text", "")
                if not text:
                    continue
                now = perf_counter()
                if first_token_at is None:
                    first_token_at = now
                    metrics["time_to_first_token"] = now - started
                metrics["completion_tokens"] = int(metrics["completion_tokens"] or 0) + 1
                yield text
            metrics["total_seconds"] = perf_counter() - started

        return generate(), metrics

    def _fit_context(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
    ) -> list[dict[str, str]]:
        """Keep recent turns inside the model's context budget.

        Tokenization differs slightly between model families, so this uses a
        conservative character estimate. The model's own tokenizer remains the
        final authority, while this prevents unbounded history from making the
        app unexpectedly slow or overflow the context window.
        """

        budget = max(256, self.context_size - max_tokens - 128)
        system_messages = [message for message in messages if message.get("role") == "system"][:1]
        conversation = [message for message in messages if message.get("role") != "system"]
        selected: list[dict[str, str]] = []
        used = 0

        for message in reversed(conversation):
            estimate = max(1, len(message.get("content", "")) // 4) + 4
            if selected and used + estimate > budget:
                break
            selected.append(message)
            used += estimate

        selected.reverse()
        return system_messages + selected

    def stop(self) -> None:
        """Request that the active stream stop at the next generated chunk."""

        self._stop_event.set()

    def close(self) -> None:
        """Release the model reference so its memory can be reclaimed."""

        self._model = None
