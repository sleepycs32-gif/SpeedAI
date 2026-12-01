from pathlib import Path

import pytest

from speedai.engine import LocalEngine


def test_missing_model_is_reported_before_optional_import() -> None:
    engine = LocalEngine(Path("does-not-exist.gguf"))
    with pytest.raises(FileNotFoundError, match="GGUF model not found"):
        engine.load()


def test_engine_starts_unloaded() -> None:
    engine = LocalEngine("model.gguf")
    assert engine.is_loaded is False


def test_stream_can_be_stopped_between_chunks() -> None:
    class FakeModel:
        def __call__(self, *_args, **_kwargs):
            for value in ("one", "two", "three"):
                yield {"choices": [{"text": value}]}

    engine = LocalEngine("unused.gguf")
    engine._model = FakeModel()
    stream, _metrics = engine.stream("hello")

    assert next(stream) == "one"
    engine.stop()
    assert list(stream) == []


def test_context_keeps_system_and_recent_messages() -> None:
    engine = LocalEngine("unused.gguf", context_size=256)
    messages = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "old " * 100},
        {"role": "assistant", "content": "old answer " * 100},
        {"role": "user", "content": "latest"},
    ]

    fitted = engine._fit_context(messages, max_tokens=64)
    assert fitted[0]["role"] == "system"
    assert fitted[-1]["content"] == "latest"
    assert len(fitted) < len(messages)
