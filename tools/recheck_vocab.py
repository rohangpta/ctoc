#!/usr/bin/env python3
"""Re-check the vocab.json 'checked' list using the sandwich method.

The original extraction may have incorrectly rejected tokens due to baseline
bugs (see REPORT.md Section 4). This tool re-probes candidates with the
sandwich method and writes results to a JSONL checkpoint file that supports
stop/resume.

Uses async HTTP/2 with concurrency to saturate the rate limit (~2K RPM at
Tier 2) instead of being latency-bound (~500 RPM serial).

Usage:
    # Test run: 2-byte candidates only
    uv run tools/recheck_vocab.py --max-bytes 2

    # Up to 4 bytes (~32 min at Tier 2)
    uv run tools/recheck_vocab.py --max-bytes 4

    # Full sweep
    uv run tools/recheck_vocab.py

    # Resume a previous run
    uv run tools/recheck_vocab.py --max-bytes 4 --resume results/recheck_001.jsonl

    # Custom RPM (default: 2000 for Tier 2)
    uv run tools/recheck_vocab.py --max-bytes 3 --rpm 100

Requires ANTHROPIC_API_KEY in environment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import httpx

VOCAB_PATH = Path(__file__).parent.parent / "vocab.json"
RESULTS_DIR = Path(__file__).parent.parent / "results"
MODEL = "claude-sonnet-4-20250514"
SANDWICH_CHAR = "§"


def iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_vocab(path: Path = VOCAB_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def load_checkpoint(path: Path) -> set[str]:
    """Load already-checked candidates from a JSONL checkpoint file.

    Only skips candidates that got a definitive result (no error field).
    Errored entries are retried on resume.
    """
    checked = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    if "error" in entry:
                        continue
                    checked.add(entry["candidate"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return checked


class RateLimiter:
    """Token bucket rate limiter for async use."""

    def __init__(self, rpm: int) -> None:
        self.interval = 60.0 / rpm
        self.lock = asyncio.Lock()
        self.last_time = 0.0

    async def acquire(self) -> None:
        async with self.lock:
            now = asyncio.get_event_loop().time()
            wait = self.interval - (now - self.last_time)
            if wait > 0:
                await asyncio.sleep(wait)
            self.last_time = asyncio.get_event_loop().time()


async def probe_one(
    client: anthropic.AsyncAnthropic,
    candidate: str,
    baseline: int,
    rate_limiter: RateLimiter,
    max_retries: int = 5,
) -> dict:
    """Probe a single candidate. Returns a checkpoint entry dict."""
    retries = 0
    while True:
        await rate_limiter.acquire()
        try:
            resp = await client.messages.count_tokens(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": SANDWICH_CHAR + candidate + SANDWICH_CHAR,
                    }
                ],
            )
            count = resp.input_tokens - baseline
            return {
                "candidate": candidate,
                "sandwich_count": count,
                "is_single": count == 1,
                "timestamp": iso_now(),
            }
        except anthropic.RateLimitError as e:
            retries += 1
            if retries > max_retries:
                return {
                    "candidate": candidate,
                    "sandwich_count": None,
                    "is_single": False,
                    "timestamp": iso_now(),
                    "error": "rate_limit",
                }
            retry_after = getattr(e.response, "headers", {}).get(
                "retry-after", None
            )
            wait = float(retry_after) if retry_after else (2**retries)
            await asyncio.sleep(wait)
        except anthropic.BadRequestError:
            # Deterministic — won't help to retry (e.g., whitespace rejection)
            return {
                "candidate": candidate,
                "sandwich_count": None,
                "is_single": False,
                "timestamp": iso_now(),
                "error": "bad_request",
            }
        except anthropic.APIError:
            retries += 1
            if retries > max_retries:
                return {
                    "candidate": candidate,
                    "sandwich_count": None,
                    "is_single": False,
                    "timestamp": iso_now(),
                    "error": "api_error",
                }
            await asyncio.sleep(2**retries)
        except Exception:
            retries += 1
            if retries > max_retries:
                return {
                    "candidate": candidate,
                    "sandwich_count": None,
                    "is_single": False,
                    "timestamp": iso_now(),
                    "error": "network_error",
                }
            await asyncio.sleep(2**retries)


async def run(args: argparse.Namespace) -> None:
    # Determine output file
    if args.resume:
        out_path = args.resume
    elif args.output:
        out_path = args.output
    else:
        RESULTS_DIR.mkdir(exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = RESULTS_DIR / f"recheck_{ts}.jsonl"

    # Load already-checked from checkpoint
    already_checked = load_checkpoint(out_path) if out_path.exists() else set()
    if already_checked:
        print(
            f"Resuming: {len(already_checked):,} already checked in {out_path}",
            file=sys.stderr,
        )

    # Load candidates
    data = load_vocab(args.vocab)
    candidates = data["checked"]

    # Filter by byte length
    filtered = []
    for c in candidates:
        byte_len = len(c.encode("utf-8"))
        if args.max_bytes is not None and byte_len > args.max_bytes:
            continue
        if byte_len < args.min_bytes:
            continue
        if c in already_checked:
            continue
        filtered.append(c)

    if args.limit is not None:
        filtered = filtered[: args.limit]

    total = len(filtered)
    byte_desc = f"{args.min_bytes}-{args.max_bytes or '∞'} bytes"
    print(f"Candidates to probe: {total:,} ({byte_desc})", file=sys.stderr)
    print(f"Output: {out_path}", file=sys.stderr)
    print(f"Rate limit: {args.rpm} RPM", file=sys.stderr)
    print(f"Concurrency: {args.concurrency}", file=sys.stderr)

    if total == 0:
        print("Nothing to do.", file=sys.stderr)
        return

    # Set up async client with HTTP/2
    http_client = httpx.AsyncClient(http2=True)
    client = anthropic.AsyncAnthropic(http_client=http_client)
    rate_limiter = RateLimiter(args.rpm)

    # Get sandwich baseline
    resp = await client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": SANDWICH_CHAR + SANDWICH_CHAR}],
    )
    baseline = resp.input_tokens
    print(f"Sandwich baseline: {baseline}", file=sys.stderr)

    # Process in batches using a semaphore for concurrency control
    semaphore = asyncio.Semaphore(args.concurrency)
    hits = 0
    errors = 0
    probed = 0
    start_time = time.monotonic()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_f = open(out_path, "a")

    async def process_one(candidate: str) -> None:
        nonlocal hits, errors, probed
        async with semaphore:
            result = await probe_one(client, candidate, baseline, rate_limiter)

        # Write result (synchronous — fast enough)
        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
        out_f.flush()

        probed += 1
        if result.get("is_single"):
            hits += 1
        if result.get("error"):
            errors += 1

        # Progress reporting
        if probed % 500 == 0 or result.get("is_single"):
            elapsed = time.monotonic() - start_time
            rate = probed / elapsed * 60 if elapsed > 0 else 0
            remaining = (total - probed) / rate if rate > 0 else 0
            pct = probed / total * 100
            hit_rate = hits / probed * 100 if probed > 0 else 0

            if result.get("is_single"):
                print(
                    f"  HIT: {repr(result['candidate']):>30s} "
                    f"[{probed:,}/{total:,} ({pct:.1f}%) "
                    f"hits={hits} ({hit_rate:.1f}%) "
                    f"{rate:.0f} RPM, ~{remaining:.0f} min left]",
                    file=sys.stderr,
                )
            else:
                print(
                    f"  [{probed:,}/{total:,} ({pct:.1f}%) "
                    f"hits={hits} ({hit_rate:.1f}%) "
                    f"{rate:.0f} RPM, ~{remaining:.0f} min left]",
                    file=sys.stderr,
                )

    # Launch all tasks (semaphore limits concurrency)
    tasks = [process_one(c) for c in filtered]
    await asyncio.gather(*tasks)

    out_f.close()
    await client.close()
    await http_client.aclose()

    # Final summary
    elapsed = time.monotonic() - start_time
    print(f"\n{'=' * 60}", file=sys.stderr)
    print(
        f"Completed: {probed:,} probed in {elapsed / 60:.1f} min "
        f"({probed / elapsed * 60:.0f} RPM effective)",
        file=sys.stderr,
    )
    if probed > 0:
        print(
            f"Hits: {hits:,} ({hits / probed * 100:.1f}%)",
            file=sys.stderr,
        )
    print(f"Errors: {errors:,}", file=sys.stderr)
    print(f"Results: {out_path}", file=sys.stderr)

    if hits > 0:
        print(f"\nRecovered tokens ({hits:,}):", file=sys.stderr)
        with open(out_path) as f:
            for line in f:
                entry = json.loads(line.strip())
                if entry.get("is_single"):
                    print(f"  {repr(entry['candidate'])}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Re-check vocab.json checked list with sandwich method"
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Only check candidates up to this byte length (default: all)",
    )
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=1,
        help="Only check candidates at least this byte length (default: 1)",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=2000,
        help="Rate limit in requests per minute (default: 2000, Tier 2)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=30,
        help="Max concurrent requests (default: 30)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume from a previous checkpoint JSONL file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL file (default: results/recheck_TIMESTAMP.jsonl)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=VOCAB_PATH,
        help="Path to vocab.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after this many probes (for testing)",
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
