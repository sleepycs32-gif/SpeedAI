"""Command-line entry point for the SpeedAI engine prototype."""

from __future__ import annotations

import argparse
import os
import sys

from .engine import DEFAULT_MAX_TOKENS, LocalEngine


def _format_seconds(value: object) -> str:
    return f"{float(value):.3f}s" if value is not None else "n/a"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fast, private local AI inference")
    parser.add_argument("--model", required=True, help="Path to a GGUF model")
    parser.add_argument("--prompt", help="Prompt to send; otherwise read stdin")
    parser.add_argument("--n-ctx", type=int, default=4096, help="Context size")
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="Layers to offload to GPU (-1 means all supported layers)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads (default: llama.cpp decides)",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompt = args.prompt if args.prompt is not None else sys.stdin.read().strip()
    if not prompt:
        print("Provide --prompt or pipe a prompt through stdin.", file=sys.stderr)
        return 2

    engine = LocalEngine(
        args.model,
        context_size=args.n_ctx,
        gpu_layers=args.n_gpu_layers,
        threads=args.threads or max(1, (os.cpu_count() or 2) - 1),
    )
    try:
        stream, metrics = engine.stream(
            prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        for text in stream:
            print(text, end="", flush=True)
        print()
        print(
            "\n[stats] first token: "
            f"{_format_seconds(metrics['time_to_first_token'])}; "
            f"generated chunks: {metrics['completion_tokens']}; "
            f"total: {_format_seconds(metrics['total_seconds'])}",
            file=sys.stderr,
        )
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"SpeedAI: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
