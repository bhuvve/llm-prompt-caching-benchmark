"""Command-line entry point.

Examples:
  prompt-cache-bench --provider claude
  prompt-cache-bench --provider claude --no-cache
  prompt-cache-bench --provider mistral --response-cache
"""

from __future__ import annotations

import argparse
import os
import sys

from . import prompt
from .benchmark import run_benchmark
from .pricing import pricing_for
from .providers import ClaudeProvider, MistralBedrockProvider
from .report import HEADER, RULE, format_footer, format_row
from .response_cache import ResponseCache


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prompt-cache-bench",
        description="Measure how much prompt caching lowers LLM input cost.",
    )
    p.add_argument("--provider", choices=["claude", "mistral"], required=True)
    p.add_argument("--model", help="Model ID (default depends on the provider).")
    p.add_argument("--no-cache", action="store_true", help="Baseline: disable prompt caching.")
    p.add_argument(
        "--response-cache",
        action="store_true",
        help="Also answer exact repeats from a local SQLite cache (cleared at start).",
    )
    p.add_argument("--rounds", type=int, default=2, help="Times to ask the question set.")
    p.add_argument("--effort", default="medium", help="Claude effort level (default: medium).")
    p.add_argument("--cache-ttl", choices=["5m", "1h"], help="Claude cache lifetime.")
    p.add_argument("--show-answers", action="store_true", help="Print round-1 answers.")
    return p


def make_provider(args: argparse.Namespace):
    use_cache = not args.no_cache
    if args.provider == "claude":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise SystemExit("Set ANTHROPIC_API_KEY to your Anthropic API key.")
        kwargs = {"model": args.model} if args.model else {}
        return ClaudeProvider(
            use_cache=use_cache, effort=args.effort, cache_ttl=args.cache_ttl, **kwargs
        )
    kwargs = {"model": args.model} if args.model else {}
    try:
        return MistralBedrockProvider(use_cache=use_cache, **kwargs)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    provider = make_provider(args)
    pricing = pricing_for(provider.model)

    response_cache = None
    if args.response_cache:
        response_cache = ResponseCache()
        response_cache.clear()

    mode = "prompt cache OFF" if args.no_cache else "prompt cache ON"
    if response_cache:
        mode += " + response cache"
    print(f"=== {args.provider} | {provider.model} | {mode} ===")
    print(
        f"$/1M tokens: input {pricing.input}  cache-write {pricing.cache_write}  "
        f"cache-read {pricing.cache_read}  output {pricing.output}\n"
    )
    print(HEADER)
    print(RULE)

    summary = run_benchmark(
        provider,
        pricing,
        prompt.static_text(),
        prompt.QUESTIONS,
        rounds=args.rounds,
        response_cache=response_cache,
        on_record=lambda rec: print(format_row(rec), flush=True),
    )
    print(format_footer(summary))

    if args.show_answers:
        print("\nAnswers (round 1):")
        for rec in summary.records:
            if rec.round == 1:
                print(f"  Q{rec.question_no}: {rec.result.text.strip()}")

    if response_cache:
        response_cache.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
