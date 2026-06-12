# Claude throughput benchmark

Measures tokens/sec and latency for Claude models through the official Anthropic
SDK, using each model's own token counts (never word/char estimates).

## Metrics

| Metric | Meaning |
|---|---|
| **TTFT** | Time to first token — latency to the first streamed delta |
| **decode throughput** | `output_tokens / (total - ttft)` — the "tokens/sec" people quote |
| **end-to-end** | `output_tokens / total` — includes TTFT |
| **inter-token latency (ITL)** | mean gap between streamed deltas |
| **cost / request** | from exact `usage` input + output tokens × current pricing |
| **AGGREGATE** (only with `--concurrency >1`) | total output tokens ÷ wall time across all concurrent streams = system throughput |

Single-stream (default) tells you how fast one response *feels*. Aggregate
(`--concurrency N`) tells you total capacity under load — they differ a lot.

> Note: API throughput reflects Anthropic's serving infrastructure and current
> load, not an intrinsic property of the model. Run at a consistent time and
> report medians.

## Setup

```powershell
pip install -r requirements.txt
```

Then provide your key one of three ways (first match wins):

```powershell
# 1. Session only — gone when you close the terminal
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# 2. .env file — gitignored, persists locally (recommended)
Copy-Item .env.example .env    # then edit .env and paste your key

# 3. ant auth login — API-scoped profile, no env var needed
```

A real environment variable overrides `.env`; `.env` only fills in what isn't
already set. The `.env` file is gitignored — never commit it.

## Run

```powershell
# default: opus 4.8, sonnet 4.6, haiku 4.5 — 10 runs each, single stream
python bench_claude.py

# more runs, longer output, write a CSV
python bench_claude.py --runs 20 --max-tokens 1200 --csv results.csv

# aggregate / loaded throughput
python bench_claude.py --concurrency 8

# include adaptive thinking (off by default — thinking tokens count as output)
python bench_claude.py --thinking

# specific models
python bench_claude.py --models claude-opus-4-8 claude-fable-5
```

## Methodology notes

- **Streaming** is used so the first delta can be timestamped (TTFT) and the
  decode phase isolated from prefill.
- **Token counts** come from `usage.output_tokens` / `count_tokens` — the model's
  own tokenizer. Don't compare token/s across providers without also comparing
  chars/sec, since tokenizers differ (Fable 5 ≈ 30% more tokens for the same text).
- **Warmup** runs are discarded; results report median + p5/p95, not single runs.
- **Refusals** (`stop_reason == "refusal"`) and API errors are counted separately
  and excluded from the throughput stats.
- **Thinking** is off by default for a clean decode measurement. With `--thinking`,
  thinking tokens are included in `output_tokens` (adaptive mode, summarized).

Cross-check your numbers against the continuously-measured leaderboards at
OpenRouter or Artificial Analysis.
