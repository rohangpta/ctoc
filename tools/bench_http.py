#!/usr/bin/env python3
"""Benchmark sync HTTP/1.1 vs async HTTP/2 for count_tokens throughput.

Demonstrates that the default Anthropic Python SDK is latency-bound at
~500 RPM due to serial HTTP/1.1 requests, while async HTTP/2 with
multiplexing can saturate the rate limit.

Usage:
    uv run tools/bench_http.py
    uv run tools/bench_http.py --requests 100

Requires ANTHROPIC_API_KEY in environment.
"""

from __future__ import annotations

import argparse
import asyncio
import time

import anthropic
import httpx

MODEL = "claude-sonnet-4-20250514"


def bench_sync_h1(n: int) -> None:
    """Sync client, HTTP/1.1 (default SDK behavior)."""
    client = anthropic.Anthropic()

    # Warmup + connection setup
    client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": "§warmup§"}],
    )

    start = time.monotonic()
    for i in range(n):
        client.messages.count_tokens(
            model=MODEL,
            messages=[{"role": "user", "content": f"§test{i}§"}],
        )
    elapsed = time.monotonic() - start
    rpm = n / elapsed * 60
    avg_ms = elapsed / n * 1000
    print(f"Sync HTTP/1.1 ({n} serial):    {elapsed:.2f}s  {rpm:.0f} RPM  {avg_ms:.0f}ms avg")


async def bench_async_h2(n: int) -> None:
    """Async client with HTTP/2 multiplexing."""
    http_client = httpx.AsyncClient(http2=True)
    client = anthropic.AsyncAnthropic(http_client=http_client)

    # Warmup + connection setup
    await client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": "§warmup§"}],
    )

    start = time.monotonic()
    tasks = [
        client.messages.count_tokens(
            model=MODEL,
            messages=[{"role": "user", "content": f"§test{i}§"}],
        )
        for i in range(n)
    ]
    await asyncio.gather(*tasks)
    elapsed = time.monotonic() - start
    rpm = n / elapsed * 60
    avg_ms = elapsed / n * 1000
    print(f"Async HTTP/2  ({n} concurrent): {elapsed:.2f}s  {rpm:.0f} RPM  {avg_ms:.0f}ms avg")

    await client.close()
    await http_client.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark count_tokens HTTP transport")
    parser.add_argument("--requests", type=int, default=50, help="Number of requests (default: 50)")
    args = parser.parse_args()

    n = args.requests
    print(f"Benchmarking {n} count_tokens calls...\n")
    bench_sync_h1(n)
    asyncio.run(bench_async_h2(n))

    print(f"\nNote: async throughput will be throttled by the rate limit in production.")
    print(f"Tier 2 = 2,000 RPM for count_tokens (separate from Messages API).")


if __name__ == "__main__":
    main()
