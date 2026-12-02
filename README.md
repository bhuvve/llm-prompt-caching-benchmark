# llm-prompt-caching-benchmark

[![CI](https://github.com/bhuvve/llm-prompt-caching-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/bhuvve/llm-prompt-caching-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Measure how much **prompt caching** lowers LLM input cost when every request carries the same
large context. This repo compares **Claude (Anthropic API)** with **Mistral Large 3 on Amazon
Bedrock**, using a ~10,000-token product catalog and policy as the shared context and asking
4 questions twice (8 calls).

## Results

| Setup | 8 calls | vs. its baseline |
|---|---|---|
| Claude Opus 5.5, no cache | $0.3943 | n/a |
| **Claude Opus 5.5, prompt caching** | **$0.1428** | **−64%** |
| Mistral Large 3 (Bedrock), no cache | $0.0330 | n/a |
| Mistral Large 3 (Bedrock), automatic prefix reuse | ≈ $0.0335 | no saving (no cache discount) |
| Mistral Large 3 (Bedrock), local response cache | $0.0168 | −49% (exact repeats only) |

Per-call output from each run is in [`results/`](results).

### Claude, call by call

```
 #  Q  new_in  c_write  c_read   out    cost$
 1  1      26     9956       0   106  0.05200   first call writes the prefix to the cache
 2  2      36        0    9956  1080  0.02374   later calls read it at $0.20/1M instead of $4/1M
 3  3      29        0    9956   554  0.01319
 4  4      30        0    9956    73  0.00357
 ...
```

## Findings

**Claude**
- One marker turns caching on: `cache_control` on the system prompt.
- The first call writes the prefix at 1.25× the input price. Later calls read it at 0.05× (Opus 5.5).
- New questions benefit too. Only the fixed prefix has to match, not the whole request.
- After caching, output tokens (including thinking) are most of the remaining cost.

**Mistral Large 3 on Amazon Bedrock**
- Explicit cache markers (`cachePoint`) are rejected for Mistral models.
- Bedrock reuses an identical prefix on its own, best effort: 4 of 8 calls in our run.
- The AWS price list has no cache-read rate for any Mistral model, so reused tokens are billed at
  the full input price. It is faster, not cheaper.
- A local response cache was the only real saving, and it helps exact repeats only.

## How it works

```
[ system prompt + catalog + policy ]  ← fixed, byte-identical every call, marked for caching
[ user question                    ]  ← changes, placed after the cached part
```

The provider fingerprints everything up to the cache marker. If that fingerprint was seen in the
last few minutes, it reuses the processed prefix instead of reading it again. No IDs are needed:
the same text produces the same fingerprint.

```python
system = [
    {
        "type": "text",
        "text": static_text,  # fixed context
        "cache_control": {"type": "ephemeral"},  # cache everything up to here
    }
]
messages = [{"role": "user", "content": question}]
```

Check `usage.cache_creation_input_tokens` (written) and `usage.cache_read_input_tokens` (hit).

**Rules for cache hits**
1. Fixed content first, changing content last.
2. No timestamps, request IDs or user names inside the cached part.
3. The cached part must meet the model's minimum length (512 tokens on Opus 5.5).
4. The cache lasts 5 minutes after last use, or 1 hour with `--cache-ttl 1h`.

## Quick start

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bhuvve/llm-prompt-caching-benchmark.git
cd llm-prompt-caching-benchmark
uv sync
```

Claude:

```bash
export ANTHROPIC_API_KEY=...                 # PowerShell: $env:ANTHROPIC_API_KEY = "..."
uv run prompt-cache-bench --provider claude
uv run prompt-cache-bench --provider claude --no-cache
```

Mistral on Amazon Bedrock:

```bash
export AWS_BEARER_TOKEN_BEDROCK=...          # Amazon Bedrock API key
uv run prompt-cache-bench --provider mistral
uv run prompt-cache-bench --provider mistral --no-cache
uv run prompt-cache-bench --provider mistral --response-cache
```

Options: `--model`, `--rounds`, `--effort` (Claude), `--cache-ttl 5m|1h` (Claude), `--show-answers`.
Each run makes real API calls and costs money (a Claude Opus 5.5 run is about $0.15–$0.40).

## Project layout

```
src/prompt_cache_bench/
  providers/claude.py           Anthropic API with cache_control
  providers/mistral_bedrock.py  Bedrock OpenAI-compatible endpoint
  benchmark.py                  runs the question set, collects per-call usage
  pricing.py                    list prices and cost math
  response_cache.py             optional SQLite exact-match cache
  prompt.py                     the fixed catalog, policy and questions
  report.py, cli.py             output table and command line
tests/                          offline tests with fake clients (no keys, no cost)
results/                        outputs from the runs above
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Pricing used

USD per 1M tokens at the time of testing. Check current pricing before relying on the numbers.

| Model | Input | Cache write | Cache read | Output |
|---|---|---|---|---|
| Claude Opus 5.5 (Anthropic API) | 4.00 | 5.00 | 0.20 | 20.00 |
| Claude Sonnet 5.5 (Anthropic API) | 2.00 | 2.50 | 0.10 | 10.00 |
| Mistral Large 3 (Bedrock, us-east-1) | 0.50 | n/a | no discount | 1.50 |

## License

[MIT](LICENSE)
