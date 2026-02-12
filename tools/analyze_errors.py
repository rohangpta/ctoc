#!/usr/bin/env python3
"""Analyze where ctoc's greedy tokenizer diverges from the Claude API.

Loads vocab.json, greedy-tokenizes a file, calls the count_tokens API,
then uses the boundary property to find exactly which spans the greedy
tokenizer over-segments.

Usage:
    uv run tools/analyze_errors.py FILE [FILE...]
    uv run tools/analyze_errors.py --summary FILE [FILE...]
    uv run tools/analyze_errors.py --find-boundaries FILE

Requires ANTHROPIC_API_KEY in environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import anthropic

VOCAB_PATH = Path(__file__).parent.parent / "vocab.json"
MODEL = "claude-sonnet-4-20250514"

# Sandwich baseline: wrapping text in § normalizes framing overhead
# across all character types. See REPORT.md Section 4.
SANDWICH_CHAR = "§"


def load_vocab(path: Path = VOCAB_PATH) -> set[str]:
    with open(path) as f:
        data = json.load(f)
    return set(data["verified"])


class TrieNode:
    __slots__ = ("children", "is_terminal")

    def __init__(self) -> None:
        self.children: dict[int, TrieNode] = {}
        self.is_terminal = False


def build_trie(vocab: set[str]) -> TrieNode:
    root = TrieNode()
    for token in vocab:
        node = root
        for byte in token.encode("utf-8"):
            if byte not in node.children:
                node.children[byte] = TrieNode()
            node = node.children[byte]
        node.is_terminal = True
    return root


def greedy_tokenize(text: str, trie: TrieNode) -> list[str]:
    """Greedy longest-match tokenization. Returns list of token strings."""
    data = text.encode("utf-8")
    tokens: list[str] = []
    pos = 0
    while pos < len(data):
        node = trie
        best_end = 0
        i = pos
        while i < len(data) and data[i] in node.children:
            node = node.children[data[i]]
            i += 1
            if node.is_terminal:
                best_end = i
        if best_end == 0:
            # Single-byte fallback
            tokens.append(data[pos : pos + 1].decode("utf-8", errors="replace"))
            pos += 1
        else:
            tokens.append(data[pos:best_end].decode("utf-8", errors="replace"))
            pos = best_end
    return tokens


def api_count_tokens(client: anthropic.Anthropic, text: str) -> int:
    """Count tokens via the Anthropic API using the sandwich method."""
    # Get sandwich baseline (cached per session)
    if not hasattr(api_count_tokens, "_baseline"):
        resp = client.messages.count_tokens(
            model=MODEL,
            messages=[{"role": "user", "content": SANDWICH_CHAR + SANDWICH_CHAR}],
        )
        api_count_tokens._baseline = resp.input_tokens
    baseline = api_count_tokens._baseline

    resp = client.messages.count_tokens(
        model=MODEL,
        messages=[
            {"role": "user", "content": SANDWICH_CHAR + text + SANDWICH_CHAR}
        ],
    )
    return resp.input_tokens - baseline


def find_boundaries_linear(
    client: anthropic.Anthropic, text: str, total: int | None = None
) -> list[int]:
    """Find all token boundaries in text using the boundary property.

    Position i is a boundary iff count(text[:i]) + count(text[i:]) == count(text).
    Returns sorted list of byte offsets where boundaries occur.

    This is expensive: O(n) API calls where n = len(text).
    Use on short segments, not entire files.
    """
    data = text.encode("utf-8")
    if total is None:
        total = api_count_tokens(client, text)

    boundaries = [0]  # start is always a boundary
    for i in range(1, len(data)):
        prefix = data[:i].decode("utf-8", errors="replace")
        suffix = data[i:].decode("utf-8", errors="replace")
        prefix_count = api_count_tokens(client, prefix)
        suffix_count = api_count_tokens(client, suffix)
        if prefix_count + suffix_count == total:
            boundaries.append(i)
    boundaries.append(len(data))
    return boundaries


def analyze_file(
    path: Path,
    vocab: set[str],
    trie: TrieNode,
    client: anthropic.Anthropic,
    *,
    verbose: bool = True,
) -> dict:
    """Analyze a single file. Returns stats dict."""
    text = path.read_text(encoding="utf-8", errors="replace")

    # Greedy tokenization
    greedy_tokens = greedy_tokenize(text, trie)
    greedy_count = len(greedy_tokens)

    # API count
    api_count = api_count_tokens(client, text)

    efficiency = api_count / greedy_count * 100 if greedy_count > 0 else 100.0
    delta = greedy_count - api_count

    result = {
        "file": str(path),
        "api_tokens": api_count,
        "greedy_tokens": greedy_count,
        "efficiency": round(efficiency, 2),
        "delta": delta,
        "delta_pct": round(delta / api_count * 100, 2) if api_count > 0 else 0,
    }

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"File: {path}")
        print(f"API tokens:    {api_count:>8,}")
        print(f"Greedy tokens: {greedy_count:>8,}")
        print(f"Efficiency:    {efficiency:>7.1f}%")
        print(f"Over-count:    +{delta:,} ({result['delta_pct']:+.1f}%)")

        # Find short-token runs (over-segmentation zones)
        short_runs = find_short_token_runs(greedy_tokens, vocab)
        if short_runs:
            total_waste = sum(r["max_waste"] for r in short_runs)
            print(f"\nShort-token runs ({len(short_runs)} regions, up to +{total_waste} waste):")
            print(f"  (runs of 2+ tokens that are each <=3 bytes — likely over-segmented)")
            # Sort by potential waste descending
            short_runs.sort(key=lambda r: r["max_waste"], reverse=True)
            shown = 0
            for run in short_runs[:30]:
                tok_strs = [repr(t) for t in run["tokens"]]
                # Truncate token list display if too long
                if len(tok_strs) > 6:
                    tok_display = " ".join(tok_strs[:4]) + f" ... ({run['token_count']} total)"
                else:
                    tok_display = " ".join(tok_strs)
                ctx = get_context(text, run["char_offset"], run["text"], width=30)
                print(
                    f"  {run['token_count']:>3} toks | "
                    f"{repr(run['text'])[:30]:>30s} | "
                    f"[{tok_display}]"
                )
                shown += 1
            if len(short_runs) > shown:
                remaining_waste = sum(r["max_waste"] for r in short_runs[shown:])
                print(
                    f"  ... and {len(short_runs) - shown} more runs "
                    f"(up to +{remaining_waste} waste)"
                )

    return result


def find_short_token_runs(
    greedy_tokens: list[str], vocab: set[str], *, max_token_bytes: int = 3
) -> list[dict]:
    """Find runs of consecutive short tokens in the greedy output.

    When greedy picks multiple short tokens in a row (e.g., three 1-2 byte
    tokens), it's likely that BPE would merge some of them into a longer
    token we don't have in the vocab. These runs are where missing vocabulary
    causes the most over-segmentation.

    A "short" token is one with <= max_token_bytes bytes.
    We only report runs of 2+ short tokens (a single short token is fine).
    """
    runs = []
    char_offset = 0
    i = 0
    while i < len(greedy_tokens):
        token = greedy_tokens[i]
        token_bytes = len(token.encode("utf-8"))
        if token_bytes <= max_token_bytes:
            # Start of a potential short-token run
            run_start = i
            run_text = token
            i += 1
            while i < len(greedy_tokens):
                t = greedy_tokens[i]
                if len(t.encode("utf-8")) <= max_token_bytes:
                    run_text += t
                    i += 1
                else:
                    break
            run_len = i - run_start
            if run_len >= 2:
                # Check if the combined text could plausibly be fewer tokens
                # (i.e., could this run be a single longer token we're missing?)
                token_list = greedy_tokens[run_start:i]
                runs.append(
                    {
                        "char_offset": char_offset,
                        "text": run_text,
                        "token_count": run_len,
                        "tokens": token_list,
                        # Best case: entire run is 1 token. Waste = run_len - 1.
                        # But more realistically, some tokens are correct boundaries.
                        "max_waste": run_len - 1,
                    }
                )
            char_offset += len(run_text)
        else:
            char_offset += len(token)
            i += 1
    return runs


def get_context(text: str, offset: int, span: str, width: int = 40) -> str:
    """Get surrounding context for a span at a character offset."""
    # Find the span in text near the offset
    idx = text.find(span, max(0, offset - 10))
    if idx == -1:
        idx = offset
    start = max(0, idx - width)
    end = min(len(text), idx + len(span) + width)
    ctx = text[start:end].replace("\n", "\\n").replace("\t", "\\t")
    return ctx


def print_summary(results: list[dict]) -> None:
    """Print a summary table of all analyzed files."""
    print(f"\n{'=' * 72}")
    print(f"{'File':<40s} {'API':>7s} {'Greedy':>7s} {'Eff%':>6s} {'Delta':>7s}")
    print(f"{'-' * 40} {'-' * 7} {'-' * 7} {'-' * 6} {'-' * 7}")

    total_api = 0
    total_greedy = 0
    for r in sorted(results, key=lambda x: x["efficiency"]):
        name = Path(r["file"]).name
        if len(name) > 39:
            name = "..." + name[-36:]
        print(
            f"{name:<40s} {r['api_tokens']:>7,} {r['greedy_tokens']:>7,} "
            f"{r['efficiency']:>5.1f}% +{r['delta']:>5,}"
        )
        total_api += r["api_tokens"]
        total_greedy += r["greedy_tokens"]

    overall_eff = total_api / total_greedy * 100 if total_greedy > 0 else 100
    total_delta = total_greedy - total_api
    print(f"{'-' * 40} {'-' * 7} {'-' * 7} {'-' * 6} {'-' * 7}")
    print(
        f"{'TOTAL':<40s} {total_api:>7,} {total_greedy:>7,} "
        f"{overall_eff:>5.1f}% +{total_delta:>5,}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze ctoc greedy tokenizer errors vs Claude API"
    )
    parser.add_argument("files", nargs="+", type=Path, help="Files to analyze")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print only summary table (no per-file details)",
    )
    parser.add_argument(
        "--find-boundaries",
        action="store_true",
        help="Find exact API token boundaries (SLOW — O(n) API calls per file, use on short files only)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=VOCAB_PATH,
        help="Path to vocab.json",
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()
    vocab = load_vocab(args.vocab)
    trie = build_trie(vocab)

    results = []
    for path in args.files:
        if not path.is_file():
            print(f"Warning: {path} is not a file, skipping", file=sys.stderr)
            continue
        result = analyze_file(
            path, vocab, trie, client, verbose=not args.summary
        )
        results.append(result)

    if len(results) > 1 or args.summary:
        print_summary(results)


if __name__ == "__main__":
    main()
