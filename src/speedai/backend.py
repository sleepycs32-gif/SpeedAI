"""Backend boundary shared by desktop and phone interfaces."""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
from pathlib import Path
from time import perf_counter
from typing import Iterator, Protocol

from .engine import DEFAULT_MAX_TOKENS


class InferenceBackend(Protocol):
    """Small contract needed by chat views and background workers."""

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], dict[str, float | int | None]]: ...

    def stop(self) -> None: ...

    def close(self) -> None: ...


def create_backend(model_path: str | Path) -> InferenceBackend:
    """Create the current llama-cpp-python backend.

    Android uses the NDK-built llama.cpp bridge; desktop uses llama-cpp-python.
    """

    if sys.platform == "android" or "ANDROID_ARGUMENT" in os.environ:
        return AndroidLlamaBackend(model_path)

    from .engine import LocalEngine

    return LocalEngine(model_path)


class AndroidLlamaBackend:
    """ctypes adapter for the NDK-built ``libspeedai_llama.so`` bridge."""

    def __init__(self, model_path: str | Path, *, context_size: int = 4096) -> None:
        self.model_path = Path(model_path)
        self.context_size = context_size
        self._library = None
        self._handle = None
        self._stop_requested = threading.Event()

    @property
    def is_loaded(self) -> bool:
        return self._handle is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        try:
            library = ctypes.CDLL("libspeedai_llama.so")
        except OSError as exc:
            raise RuntimeError(
                "Android inference library is missing. Build it with "
                "native/build_android.sh before packaging the APK."
            ) from exc

        library.speedai_llama_create.argtypes = [ctypes.c_char_p, ctypes.c_int32]
        library.speedai_llama_create.restype = ctypes.c_void_p
        library.speedai_llama_last_error.argtypes = []
        library.speedai_llama_last_error.restype = ctypes.c_char_p
        library.speedai_llama_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        library.speedai_llama_generate.restype = ctypes.c_int32
        library.speedai_llama_stop.argtypes = [ctypes.c_void_p]
        library.speedai_llama_destroy.argtypes = [ctypes.c_void_p]
        handle = library.speedai_llama_create(
            str(self.model_path).encode("utf-8"), self.context_size
        )
        if not handle:
            message = library.speedai_llama_last_error()
            raise RuntimeError(message.decode("utf-8", errors="replace") if message else "Model load failed.")
        self._library = library
        self._handle = handle

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
    ) -> tuple[Iterator[str], dict[str, float | int | None]]:
        self.load()
        self._stop_requested.clear()
        started = perf_counter()
        metrics: dict[str, float | int | None] = {
            "time_to_first_token": None,
            "total_seconds": None,
            "completion_tokens": 0,
            "context_messages": len(messages),
        }
        events: queue.Queue[tuple[str, object]] = queue.Queue()
        roles_bytes = [message["role"].encode("utf-8") for message in messages]
        contents_bytes = [message["content"].encode("utf-8") for message in messages]
        roles = (ctypes.c_char_p * len(messages))(*roles_bytes)
        contents = (ctypes.c_char_p * len(messages))(*contents_bytes)
        callback_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)

        def on_token(data: bytes, _user_data: int) -> int:
            events.put(("token", data.decode("utf-8", errors="replace")))
            return 0

        callback = callback_type(on_token)

        def run() -> None:
            result = self._library.speedai_llama_generate(
                self._handle,
                roles,
                contents,
                len(messages),
                max_tokens,
                temperature,
                callback,
                None,
            )
            if result < 0:
                error = self._library.speedai_llama_last_error()
                events.put(("error", error.decode("utf-8", errors="replace") if error else "Generation failed."))
            events.put(("done", result))

        def generate() -> Iterator[str]:
            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            first = True
            try:
                while True:
                    kind, value = events.get()
                    if kind == "token":
                        if first:
                            metrics["time_to_first_token"] = perf_counter() - started
                            first = False
                        metrics["completion_tokens"] = int(metrics["completion_tokens"] or 0) + 1
                        yield str(value)
                    elif kind == "error":
                        raise RuntimeError(str(value))
                    elif kind == "done":
                        break
            finally:
                worker.join()
                metrics["total_seconds"] = perf_counter() - started

        return generate(), metrics

    def stop(self) -> None:
        self._stop_requested.set()
        if self._library and self._handle:
            self._library.speedai_llama_stop(self._handle)

    def close(self) -> None:
        if self._library and self._handle:
            self._library.speedai_llama_destroy(self._handle)
        self._handle = None
        self._library = None
