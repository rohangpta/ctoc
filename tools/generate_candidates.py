#!/usr/bin/env python3
"""Generate new token candidates from case variants, space-prefixes, and
cross-referencing against tiktoken vocabularies.

Produces a candidate list that can be fed to recheck_vocab.py for probing,
or probes directly with --probe.

Sources:
  1. Case variants: UPPER and Title versions of verified tokens
  2. Space-prefix: add leading space to tokens that don't have one
  3. tiktoken cross-ref: decode every token ID from cl100k_base and o200k_base,
     keep those not in verified or checked

Usage:
    # Just generate candidates (no API calls)
    uv run tools/generate_candidates.py --output candidates.txt

    # Generate and probe immediately
    uv run tools/generate_candidates.py --probe --rpm 2000

    # Only specific sources
    uv run tools/generate_candidates.py --sources case,space,tiktoken --probe

Requires ANTHROPIC_API_KEY for --probe mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import tiktoken

VOCAB_PATH = Path(__file__).parent.parent / "vocab.json"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def load_vocab(path: Path = VOCAB_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def generate_case_variants(verified: set[str], checked: set[str]) -> list[str]:
    """UPPER and Title case variants of verified tokens."""
    candidates = set()
    for t in verified:
        for v in [t.upper(), t.title()]:
            if v != t and v not in verified and v not in checked:
                candidates.add(v)
    return sorted(candidates)


def generate_space_prefix(verified: set[str], checked: set[str]) -> list[str]:
    """Add space prefix to tokens that don't have one."""
    candidates = set()
    for t in verified:
        if not t.startswith(" ") and len(t) >= 2:
            sp = " " + t
            if sp not in verified and sp not in checked:
                candidates.add(sp)
    return sorted(candidates)


def generate_tiktoken_crossref(
    verified: set[str], checked: set[str]
) -> list[str]:
    """Tokens from tiktoken that aren't in our verified or checked sets."""
    candidates = set()

    for encoding_name in ["cl100k_base", "o200k_base"]:
        enc = tiktoken.get_encoding(encoding_name)
        n = enc.n_vocab

        for token_id in range(n):
            try:
                token_bytes = enc.decode_single_token_bytes(token_id)
                token_str = token_bytes.decode("utf-8", errors="strict")
            except (KeyError, UnicodeDecodeError):
                continue

            if token_str not in verified and token_str not in checked:
                candidates.add(token_str)

    return sorted(candidates)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate new token candidates and optionally probe them"
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="case,space,tiktoken",
        help="Comma-separated sources: case,space,tiktoken (default: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write candidate list to file (one per line)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Probe candidates against count_tokens API",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=2000,
        help="Rate limit for probing (default: 2000)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=30,
        help="Max concurrent probe requests (default: 30)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=VOCAB_PATH,
        help="Path to vocab.json",
    )
    args = parser.parse_args()

    sources = set(args.sources.split(","))
    data = load_vocab(args.vocab)
    verified = set(data["verified"])
    checked = set(data["checked"])

    all_candidates = []

    if "case" in sources:
        case = generate_case_variants(verified, checked)
        print(f"Case variants: {len(case):,}", file=sys.stderr)
        all_candidates.extend(case)

    if "space" in sources:
        space = generate_space_prefix(verified, checked)
        print(f"Space-prefix:  {len(space):,}", file=sys.stderr)
        all_candidates.extend(space)

    if "tiktoken" in sources:
        tk = generate_tiktoken_crossref(verified, checked)
        print(f"tiktoken xref: {len(tk):,}", file=sys.stderr)
        all_candidates.extend(tk)

    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for c in all_candidates:
        if c not in seen:
            seen.add(c)
            deduped.append(c)

    print(
        f"Total unique:  {len(deduped):,} "
        f"(~{len(deduped) / 2000:.0f} min at 2K RPM)",
        file=sys.stderr,
    )

    if args.output:
        with open(args.output, "w") as f:
            for c in deduped:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"Written to {args.output}", file=sys.stderr)

    if args.probe:
        import os

        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("Error: ANTHROPIC_API_KEY not set", file=sys.stderr)
            sys.exit(1)

        asyncio.run(probe_candidates(deduped, args))

    if not args.output and not args.probe:
        # Just print candidates to stdout
        for c in deduped:
            print(json.dumps(c, ensure_ascii=False))


async def probe_candidates(candidates: list[str], args: argparse.Namespace) -> None:
    """Probe candidates using the sandwich method (reuses recheck_vocab logic)."""
    import anthropic
    import httpx

    MODEL = "claude-sonnet-4-20250514"
    SANDWICH_CHAR = "§"

    RESULTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"newcandidates_{ts}.jsonl"

    http_client = httpx.AsyncClient(http2=True)
    client = anthropic.AsyncAnthropic(http_client=http_client)

    # Import the rate limiter and probe function from recheck_vocab
    from recheck_vocab import RateLimiter, probe_one

    rate_limiter = RateLimiter(args.rpm)

    # Get baseline
    resp = await client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": SANDWICH_CHAR + SANDWICH_CHAR}],
    )
    baseline = resp.input_tokens
    print(f"Sandwich baseline: {baseline}", file=sys.stderr)

    semaphore = asyncio.Semaphore(args.concurrency)
    hits = 0
    errors = 0
    probed = 0
    total = len(candidates)
    start_time = time.monotonic()

    out_f = open(out_path, "a")

    async def process_one(candidate: str) -> None:
        nonlocal hits, errors, probed
        async with semaphore:
            result = await probe_one(client, candidate, baseline, rate_limiter)

        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
        out_f.flush()

        probed += 1
        if result.get("is_single"):
            hits += 1
        if result.get("error"):
            errors += 1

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

    tasks = [process_one(c) for c in candidates]
    await asyncio.gather(*tasks)

    out_f.close()
    await client.close()
    await http_client.aclose()

    elapsed = time.monotonic() - start_time
    print(f"\n{'=' * 60}", file=sys.stderr)
    print(
        f"Completed: {probed:,} probed in {elapsed / 60:.1f} min "
        f"({probed / elapsed * 60:.0f} RPM effective)",
        file=sys.stderr,
    )
    if probed > 0:
        print(f"Hits: {hits:,} ({hits / probed * 100:.1f}%)", file=sys.stderr)
    print(f"Errors: {errors:,}", file=sys.stderr)
    print(f"Results: {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
