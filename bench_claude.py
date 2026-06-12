#!/usr/bin/env python3
"""
Claude throughput benchmark.

Measures, per model, with the official Anthropic SDK:
  - TTFT            time to first token (latency to first streamed delta)
  - decode tok/s    output_tokens / (total - ttft)   <- the "tokens/sec" people quote
  - e2e tok/s       output_tokens / total            <- includes TTFT
  - ITL ms          mean inter-token latency
  - cost            from exact input/output token counts

Every number is derived from the model's OWN token counts (usage.output_tokens
and count_tokens), never from len(text) or word counts.

Usage:
  python bench_claude.py
  python bench_claude.py --models claude-opus-4-8 claude-sonnet-4-6 claude-haiku-4-5
  python bench_claude.py --runs 20 --warmup 2 --max-tokens 800
  python bench_claude.py --concurrency 8         # aggregate (loaded) throughput
  python bench_claude.py --csv results.csv
  python bench_claude.py --thinking              # measure with adaptive thinking on

Requires:  pip install anthropic
Auth:      set ANTHROPIC_API_KEY  (or `ant auth login`)
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import anthropic

# Load ANTHROPIC_API_KEY from a local .env if present (pip install python-dotenv).
# A real environment variable still wins — .env only fills in what isn't set.
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

# Pricing per 1M tokens (input, output). Update from platform.claude.com/docs/en/pricing.
PRICING = {
    "claude-fable-5":          (10.00, 50.00),
    "claude-opus-4-8":         (5.00,  25.00),
    "claude-opus-4-7":         (5.00,  25.00),
    "claude-opus-4-6":         (5.00,  25.00),
    "claude-sonnet-4-6":       (3.00,  15.00),
    "claude-haiku-4-5":        (1.00,   5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
}

DEFAULT_MODELS = ["claude-opus-4-8", "claude-sonnet-4-6", "claude-haiku-4-5"]

# A prompt that reliably produces a few hundred tokens of plain prose.
DEFAULT_PROMPT = (
    "Write an essay of about 600 words on how ocean currents regulate the "
    "Earth's climate. Use full paragraphs, no headings, no lists."
)


@dataclass
class RunResult:
    ttft: float          # seconds to first streamed delta
    total: float         # seconds, request sent -> stream finished
    output_tokens: int   # exact, from usage
    input_tokens: int    # exact, from usage
    delta_count: int     # number of streamed text deltas (for ITL)
    stop_reason: str
    error: str | None = None

    @property
    def decode_tps(self) -> float:
        gen = self.total - self.ttft
        return self.output_tokens / gen if gen > 0 else 0.0

    @property
    def e2e_tps(self) -> float:
        return self.output_tokens / self.total if self.total > 0 else 0.0

    @property
    def itl_ms(self) -> float:
        # mean inter-token latency over the decode phase
        gaps = self.delta_count - 1
        gen = self.total - self.ttft
        return (gen / gaps * 1000) if gaps > 0 else 0.0


def one_request(client, model, prompt, max_tokens, thinking) -> RunResult:
    """Stream a single request and time it. Token counts come from usage."""
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    if thinking:
        # Adaptive is the only on-mode for Opus 4.8/4.7/Fable; summarized so the
        # first thinking delta arrives quickly and TTFT stays meaningful.
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}

    t0 = time.perf_counter()
    ttft = None
    delta_count = 0
    try:
        with client.messages.stream(**kwargs) as stream:
            for event in stream:
                if event.type == "content_block_delta":
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    delta_count += 1
            final = stream.get_final_message()
        total = time.perf_counter() - t0
    except anthropic.APIError as e:
        return RunResult(0, 0, 0, 0, 0, "error", error=f"{type(e).__name__}: {e}")

    usage = final.usage
    return RunResult(
        ttft=ttft if ttft is not None else total,
        total=total,
        output_tokens=usage.output_tokens,
        input_tokens=usage.input_tokens,
        delta_count=delta_count,
        stop_reason=final.stop_reason or "",
    )


def pct(values, p):
    if not values:
        return 0.0
    return statistics.quantiles(values, n=100)[p - 1] if len(values) > 1 else values[0]


def summarize(model, runs: list[RunResult], wall: float, concurrency: int):
    ok = [r for r in runs if r.error is None]
    errs = [r for r in runs if r.error is not None]
    refusals = [r for r in ok if r.stop_reason == "refusal"]
    usable = [r for r in ok if r.stop_reason != "refusal"]

    in_price, out_price = PRICING.get(model, (0.0, 0.0))

    print(f"\n{'='*70}\n{model}   (n={len(usable)} usable"
          + (f", {len(errs)} errors" if errs else "")
          + (f", {len(refusals)} refusals" if refusals else "") + ")")
    print("-" * 70)

    if not usable:
        for e in errs[:3]:
            print(f"  ! {e.error}")
        return None

    decode = sorted(r.decode_tps for r in usable)
    e2e = sorted(r.e2e_tps for r in usable)
    ttfts = sorted(r.ttft for r in usable)
    itls = sorted(r.itl_ms for r in usable)
    out_toks = [r.output_tokens for r in usable]
    in_toks = [r.input_tokens for r in usable]

    def line(label, vals, unit, lo_better=False):
        med = statistics.median(vals)
        p95 = pct(vals, 95)
        tag = "p95" if not lo_better else "p95"
        print(f"  {label:<22} {med:>8.1f} {unit:<6}  (p5 {pct(vals,5):.1f} / {tag} {p95:.1f})")

    line("TTFT", [t * 1000 for t in ttfts], "ms", lo_better=True)
    line("decode throughput", decode, "tok/s")
    line("end-to-end", e2e, "tok/s")
    line("inter-token latency", itls, "ms", lo_better=True)
    print(f"  {'output tokens':<22} {int(statistics.median(out_toks)):>8} tok    "
          f"(input {int(statistics.median(in_toks))})")

    # cost per request (median token counts)
    cost = (statistics.median(in_toks) * in_price
            + statistics.median(out_toks) * out_price) / 1_000_000
    print(f"  {'cost / request':<22} ${cost:>7.5f}")

    if concurrency > 1:
        total_out = sum(out_toks)
        agg = total_out / wall if wall > 0 else 0
        print(f"  {'AGGREGATE @ c=' + str(concurrency):<22} {agg:>8.1f} tok/s  "
              f"(system throughput across all concurrent streams)")

    return {
        "model": model,
        "n": len(usable),
        "ttft_ms_median": round(statistics.median(ttfts) * 1000, 1),
        "decode_tps_median": round(statistics.median(decode), 1),
        "decode_tps_p95": round(pct(decode, 95), 1),
        "e2e_tps_median": round(statistics.median(e2e), 1),
        "itl_ms_median": round(statistics.median(itls), 1),
        "out_tokens_median": int(statistics.median(out_toks)),
        "in_tokens_median": int(statistics.median(in_toks)),
        "cost_per_req": round(cost, 6),
        "concurrency": concurrency,
        "errors": len(errs),
        "refusals": len(refusals),
    }


def run_model(client, model, args) -> list[RunResult]:
    # Optional: confirm exact input token count up front (model-specific tokenizer).
    try:
        ct = client.messages.count_tokens(
            model=model, messages=[{"role": "user", "content": args.prompt}]
        )
        print(f"  prompt = {ct.input_tokens} input tokens (count_tokens, {model})")
    except anthropic.APIError as e:
        print(f"  (count_tokens skipped: {e})")

    # Warmup runs (discarded) so the first measured run isn't cold.
    for _ in range(args.warmup):
        one_request(client, model, args.prompt, args.max_tokens, args.thinking)

    results: list[RunResult] = []
    if args.concurrency > 1:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(one_request, client, model, args.prompt,
                                args.max_tokens, args.thinking)
                    for _ in range(args.runs)]
            for f in as_completed(futs):
                results.append(f.result())
    else:
        for i in range(args.runs):
            r = one_request(client, model, args.prompt, args.max_tokens, args.thinking)
            results.append(r)
            mark = "x" if r.error else ("R" if r.stop_reason == "refusal" else ".")
            sys.stdout.write(mark)
            sys.stdout.flush()
        sys.stdout.write("\n")
    return results


def main():
    ap = argparse.ArgumentParser(description="Claude tokens/sec throughput benchmark")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--runs", type=int, default=10, help="measured runs per model")
    ap.add_argument("--warmup", type=int, default=1, help="discarded warmup runs")
    ap.add_argument("--concurrency", type=int, default=1,
                    help=">1 measures aggregate (loaded) throughput")
    ap.add_argument("--thinking", action="store_true",
                    help="enable adaptive thinking (otherwise thinking is off)")
    ap.add_argument("--csv", help="write per-model summary rows to this CSV")
    args = ap.parse_args()

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY / ant profile

    print(f"prompt: {args.prompt[:60]}{'...' if len(args.prompt) > 60 else ''}")
    print(f"max_tokens={args.max_tokens}  runs={args.runs}  warmup={args.warmup}"
          f"  concurrency={args.concurrency}  thinking={args.thinking}")

    rows = []
    for model in args.models:
        print(f"\n>>> {model}")
        t0 = time.perf_counter()
        results = run_model(client, model, args)
        wall = time.perf_counter() - t0
        row = summarize(model, results, wall, args.concurrency)
        if row:
            rows.append(row)

    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {len(rows)} rows -> {args.csv}")


if __name__ == "__main__":
    main()
