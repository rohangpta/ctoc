#!/usr/bin/env python3
"""Find specific missing tokens by probing short-token runs against the API.

Takes the output of greedy tokenization, identifies runs of short tokens,
deduplicates them, and checks the concatenated text against count_tokens
to find which sequences are actually fewer API tokens than greedy predicted.

Usage:
    uv run tools/find_missing_tokens.py FILE [FILE...]
    uv run tools/find_missing_tokens.py --top 50 FILE [FILE...]

Requires ANTHROPIC_API_KEY in environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import anthropic

VOCAB_PATH = Path(__file__).parent.parent / "vocab.json"
MODEL = "claude-sonnet-4-20250514"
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
    """Greedy longest-match tokenization."""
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
            tokens.append(data[pos : pos + 1].decode("utf-8", errors="replace"))
            pos += 1
        else:
            tokens.append(data[pos:best_end].decode("utf-8", errors="replace"))
            pos = best_end
    return tokens


_sandwich_baseline: int | None = None


def api_count_tokens(client: anthropic.Anthropic, text: str) -> int:
    """Count tokens via the Anthropic API using the sandwich method."""
    global _sandwich_baseline
    if _sandwich_baseline is None:
        resp = client.messages.count_tokens(
            model=MODEL,
            messages=[{"role": "user", "content": SANDWICH_CHAR + SANDWICH_CHAR}],
        )
        _sandwich_baseline = resp.input_tokens

    resp = client.messages.count_tokens(
        model=MODEL,
        messages=[
            {"role": "user", "content": SANDWICH_CHAR + text + SANDWICH_CHAR}
        ],
    )
    return resp.input_tokens - _sandwich_baseline


def extract_ngram_candidates(
    greedy_tokens: list[str],
    *,
    min_ngram: int = 2,
    max_ngram: int = 6,
    max_token_bytes: int = 4,
) -> Counter[str]:
    """Extract candidate token sequences from greedy output.

    Looks at all n-grams of short tokens (<=max_token_bytes each) and
    counts how often each unique concatenation appears. These are the
    candidates most likely to represent missing vocabulary entries.
    """
    candidates: Counter[str] = Counter()

    for n in range(min_ngram, max_ngram + 1):
        for i in range(len(greedy_tokens) - n + 1):
            window = greedy_tokens[i : i + n]
            # All tokens in the window must be "short"
            if all(len(t.encode("utf-8")) <= max_token_bytes for t in window):
                concat = "".join(window)
                # Skip if the concat is too long to plausibly be a single token
                if len(concat.encode("utf-8")) <= 64:
                    candidates[concat] += 1

    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find missing vocabulary tokens by probing the API"
    )
    parser.add_argument("files", nargs="+", type=Path, help="Files to analyze")
    parser.add_argument(
        "--top",
        type=int,
        default=100,
        help="Number of top candidates to probe (default: 100)",
    )
    parser.add_argument(
        "--max-ngram",
        type=int,
        default=6,
        help="Max n-gram size to consider (default: 6)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=VOCAB_PATH,
        help="Path to vocab.json",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Write discovered tokens to JSON file",
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()
    vocab = load_vocab(args.vocab)
    trie = build_trie(vocab)

    # Collect all greedy tokens across files
    all_candidates: Counter[str] = Counter()
    total_api = 0
    total_greedy = 0

    for path in args.files:
        if not path.is_file():
            print(f"Warning: {path} not a file, skipping", file=sys.stderr)
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        greedy_tokens = greedy_tokenize(text, trie)
        api_count = api_count_tokens(client, text)

        total_api += api_count
        total_greedy += len(greedy_tokens)
        print(
            f"{path.name}: {api_count:,} API / {len(greedy_tokens):,} greedy "
            f"({api_count/len(greedy_tokens)*100:.1f}%)",
            file=sys.stderr,
        )

        candidates = extract_ngram_candidates(
            greedy_tokens, max_ngram=args.max_ngram
        )
        all_candidates += candidates

    # Filter out candidates already in vocab
    filtered = {
        text: count
        for text, count in all_candidates.items()
        if text not in vocab
    }

    # Sort by frequency (most common = most impact if it's a real token)
    top_candidates = sorted(filtered.items(), key=lambda x: -x[1])[: args.top]

    print(f"\nTotal: {total_api:,} API / {total_greedy:,} greedy", file=sys.stderr)
    print(f"Unique candidates to probe: {len(filtered):,}", file=sys.stderr)
    print(f"Probing top {len(top_candidates)}...\n", file=sys.stderr)

    # Probe each candidate against the API
    discovered: list[dict] = []
    confirmed_missing: list[dict] = []
    probed = 0

    for text, freq in top_candidates:
        greedy_count = len(greedy_tokenize(text, trie))
        api_count = api_count_tokens(client, text)
        probed += 1

        savings = greedy_count - api_count
        is_single = api_count == 1
        is_better = api_count < greedy_count

        entry = {
            "text": text,
            "freq": freq,
            "greedy": greedy_count,
            "api": api_count,
            "savings": savings,
            "total_savings": savings * freq,
        }

        if is_single:
            discovered.append(entry)
            marker = " *** SINGLE TOKEN ***"
        elif is_better:
            confirmed_missing.append(entry)
            marker = f" (saves {savings})"
        else:
            marker = ""

        if is_single or is_better:
            print(
                f"  [{probed:>3}/{len(top_candidates)}] "
                f"{repr(text):>30s}  freq={freq:>4}  "
                f"greedy={greedy_count} api={api_count}"
                f"  saves={savings}x{freq}={savings*freq}{marker}"
            )

        # Rate limiting — be nice to the API
        if probed % 50 == 0:
            print(
                f"  ... probed {probed}/{len(top_candidates)}, "
                f"found {len(discovered)} single tokens, "
                f"{len(confirmed_missing)} multi-token savings",
                file=sys.stderr,
            )

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Probed: {probed} candidates")
    print(f"Single tokens discovered: {len(discovered)}")
    print(f"Multi-token savings found: {len(confirmed_missing)}")

    if discovered:
        total_impact = sum(d["total_savings"] for d in discovered)
        print(f"\nNew single tokens (add to vocab.json):")
        for d in sorted(discovered, key=lambda x: -x["total_savings"]):
            print(
                f"  {repr(d['text']):>30s}  "
                f"freq={d['freq']:>4}  "
                f"saves {d['savings']}x{d['freq']}={d['total_savings']} tokens"
            )
        print(f"\nTotal impact on this corpus: -{total_impact} tokens")

    if confirmed_missing:
        total_impact = sum(d["total_savings"] for d in confirmed_missing)
        print(f"\nMulti-token sequences that compress better:")
        for d in sorted(confirmed_missing, key=lambda x: -x["total_savings"]):
            print(
                f"  {repr(d['text']):>30s}  "
                f"freq={d['freq']:>4}  "
                f"greedy={d['greedy']} -> api={d['api']}  "
                f"saves {d['total_savings']}"
            )
        print(f"\nTotal impact on this corpus: -{total_impact} tokens")

    # Write JSON output
    if args.json_out:
        output = {
            "discovered_tokens": [d["text"] for d in discovered],
            "multi_token_savings": confirmed_missing,
            "stats": {
                "probed": probed,
                "single_tokens_found": len(discovered),
                "multi_token_savings_found": len(confirmed_missing),
            },
        }
        args.json_out.write_text(json.dumps(output, indent=2, ensure_ascii=False))
        print(f"\nWrote results to {args.json_out}", file=sys.stderr)


if __name__ == "__main__":
    main()
