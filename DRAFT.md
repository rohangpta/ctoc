# Reverse-Engineering Claude Token Counts (Without Anthropic's Tokenizer)

Claude 3+ doesn't ship with a public tokenizer.

If you are building coding agents, that is a practical problem. You either:

1. Call `count_tokens` for everything (slow, online, awkward).
2. Use a proxy estimator (`tiktoken`, `bytes/4`) and accept large systematic error.

I wanted an offline tool that was good enough to run on every repo before deciding what goes into context.

So I reverse-engineered a large chunk of Claude's vocabulary from the `count_tokens` API and built `ctoc`: `cloc`, but token-aware.

Current result: a greedy offline estimator that lands around 95-96% of API counts on real code/docs, backed by a 36,495-token verified vocabulary.

## Probing the count_tokens API

### The split invariant

The obvious approach — send a candidate string, subtract a fixed baseline, check if the result is 1 — mostly works until it quietly fails.

The property that actually made this tractable:

> Position `i` is a token boundary in `s` iff `count(s[:i]) + count(s[i:]) == count(s)`.

If no token crosses the split, the two sides tokenize independently. This gives O(n) boundary detection for any string, and a way to debug segmentation behavior without knowing merge order.

A subtlety: BPE token count is not monotonic with string length. A longer string can tokenize into fewer tokens (because a longer merge becomes available), so binary search on "token boundary" is not valid. The split invariant sidesteps this entirely.

### Three API quirks that nearly broke everything

The core issue is that API counts are not just `len(tokenizer(text))`. They include chat framing and input normalization. That matters when you are running hundreds of thousands of probes.

**1) Baseline changed by first character type.** Single-char probes starting with letters, digits, and some Unicode classes had different effective overhead. A baseline calibrated on `"a"` caused digit-starting candidates to look 1 token larger than they really were. Consequence: many valid numeric tokens got rejected.

**2) Trailing newline stripping.** Inputs with trailing `\n` could return the same raw count as inputs without it. Consequence: newline-ending candidates produced false positives.

**3) Control-character stripping.** Some control chars are normalized/stripped in preprocessing. Consequence: junk candidates looked like 0/negative effective tokens under naive subtraction logic.

### The fix: sandwich counting

Wrap every probe between markers:

```python
def count_tokens(text: str) -> int:
    marker = "\u00A7"
    base = raw_count(marker + marker)
    return raw_count(marker + text + marker) - base
```

This normalizes overhead behavior, prevents trailing-newline edge cases, and avoids boundary effects while probing candidate payloads. Without this, extraction quality was noisy. With it, measurements became stable enough to iterate.

## Narrowing the search space

A naive brute-force search over all possible byte strings is exponential and hopeless. The search space for tokens of length 1-64 over 256 byte values is astronomical. You need strategies that concentrate API calls on high-probability candidates.

### Cross-tokenizer mining (~93% of all hits)

The highest-yield strategy by far: decode vocab items from existing BPE tokenizers (tiktoken, HuggingFace models), test each candidate against Claude with sandwich counting, keep only single-token hits.

Intuition: tokenizers trained on overlapping internet/programming corpora converge on many of the same subwords.

| Source | Vocab size | Hit rate | New tokens found |
|---|---|---|---|
| tiktoken cl100k_base (GPT-4) | 100K | ~46% | ~29,000 |
| tiktoken o200k_base (GPT-4o) | 200K | ~15% | ~4,000 |
| 11 HuggingFace multilingual models | 150-250K each | 2-74% | ~3,800 |

Sorting multilingual candidates by cross-tokenizer frequency (tokens appearing in more tokenizers checked first) gave a 74% hit rate on the first 1,000 candidates, declining to ~2% by 20K.

### Targeted probing for the long tail

Lower-yield but still meaningful:

- **Digit token recovery (~1,006 tokens):** After fixing the baseline bug, re-checked all digit-starting candidates. Almost all 3-digit numbers (`916`, `030`, `271`) turned out to be single tokens.
- **Repeated-character probing (~139 tokens):** BPE creates single tokens for specific lengths of repeated characters (`=`, `-`, etc.) up to length 64. The patterns are non-monotonic — `"=" * 7` is 2 tokens but `"=" * 8` is 1.
- **Whitespace tokens:** Space sequences 1-16, tab sequences 1-4, and newline variants are each single tokens. Critical for code indentation accuracy.

## Results

### Vocabulary snapshot

| Metric | Value |
|---|---:|
| Verified tokens | 36,495 |
| Checked candidates | 276,640 |
| ASCII | 33,339 |
| Unicode | 3,156 |
| Space-prefixed tokens | 18,328 |

### Estimator quality (greedy longest-match)

| Corpus | Efficiency (`API / greedy`) |
|---|---:|
| Python source | 96.1% |
| Mixed code + docs | 95.1% |
| English prose | 99.2% |

Greedy usually over-segments a bit (more tokens than API), which is acceptable for context budgeting.

### Building `ctoc`

`ctoc` is deliberately boring:

- embed the verified vocab into a C++ binary at build time
- build a trie
- greedy longest-match over file bytes
- fallback unknown byte => 1 token
- aggregate by extension or file

No runtime Python deps. Fast enough to run as a preflight check in local workflows.

### Where this still fails

The misses are patterned, not random — and they are almost entirely missing vocabulary, not algorithmic divergence:

1. ALL-CAPS and odd subword fragments (tokens we never extracted)
2. long-tail Unicode (tokens outside our probing coverage)
3. rare merges that produce tokens absent from any cross-referenced tokenizer

Also, this is inherently model-time sensitive: Anthropic can change tokenizer behavior later. So this should be framed as an *offline estimator with quantified error*, not a canonical tokenizer.

### Practical take

For agent engineering, 95-96% with predictable over-counting is very usable. It beats slow API-only counting for every local decision, and it beats naive proxies by a wide margin.

I would use this as:

- default local estimator
- optional API check for high-stakes boundary decisions

---

## Appendix A: What didn't work — the neural network approach

Before the vocabulary extraction approach, I tried training a small neural network to predict token counts directly.

The idea was appealing: train a byte-level CNN on (text, count) pairs collected from the API, and use the model as a fast offline predictor. No vocabulary needed, no tokenizer reverse-engineering — just learn the mapping end-to-end.

Architecture: byte embedding (256 values) into a 4-layer dilated CNN with a regression head. ~800K parameters. Target was sub-millisecond CPU inference.

I collected ~50K training samples via the `count_tokens` API and trained the model. The result: **~50% accuracy**. The model learned rough correlations between text length and token count, but couldn't capture the precise subword segmentation that determines exact counts. The commit message summarized it well: "turns out replication of `len(tokenizer(x))` in a smaller parameter model / without the right objective is still hard."

The fundamental problem: token counting is a *discrete combinatorial* operation (BPE segmentation), and a small regression model can't learn the sharp boundaries between "this 3-character sequence is 1 token" and "this other 3-character sequence is 3 tokens." The vocabulary-based approach replaced a learning problem with a lookup problem, which turned out to be much more tractable.

## Appendix B: Why greedy got so close

DP only improved around 0.3-0.4% vs greedy on representative files. So the remaining error is mostly missing vocabulary, not algorithmic laziness. But why is greedy so close to optimal in the first place?

This is worth pausing on, because it is not obvious. Greedy longest-match and BPE merge-order produce *different segmentations*. But the token *counts* are nearly identical.

There is now a reasonable theoretical picture for this:

1. **BPE vocabularies are built for greedy compression.** Zouhar et al. (2023) formalize BPE training as greedy submodular maximization of a compression utility. The vocabulary is constructed bottom-up: every multi-character token was formed by merging two shorter tokens that are also in the vocabulary. This hierarchical structure means the longest token at any position tends to be the one BPE would also select.

2. **Byte-level completeness prevents dead ends.** BPE vocabularies always include single-byte fallback tokens. A left-to-right greedy pass can never paint itself into a corner — every suffix is tokenizable. This eliminates the primary failure mode of greedy algorithms on arbitrary dictionaries.

3. **BPE training has an implicit left-to-right bias.** Sawada & Goyal (2025) observe that BPE merge training processes strings left-to-right and breaks frequency ties in left-to-right order. The vocabulary is implicitly shaped for left-to-right greedy consumption. They show empirically that greedy left-to-right encoding over a BPE vocabulary matches or *exceeds* standard merge-order BPE on downstream tasks.

4. **Disagreements are count-neutral swaps.** Where greedy and BPE disagree, the result is typically a rearrangement of boundaries, not a net increase in tokens. `['hell', 'ooo']` vs `['hello', 'oo']` — different boundaries, same count. Rajaraman et al. (2024) quantify this: even provably optimal (DP) segmentation saves only 3-5% of tokens versus greedy on average.

A caveat: Anthropic hasn't confirmed Claude's tokenizer algorithm. The behavioral evidence (hierarchical subword vocabulary, space-prefixed tokens, byte-level fallbacks, high overlap with known BPE tokenizers) is consistent with BPE, but could also be Unigram or a variant. The counting argument above doesn't actually depend on BPE specifically — it holds for any vocabulary with hierarchical structure and byte-level completeness.

The upshot: when you have the complete vocabulary, greedy and merge-order counting converge regardless of the tokenization algorithm. The 4-5% gap in `ctoc` is not greedy-vs-tokenizer divergence — it is missing tokens forcing over-segmentation. If the vocabulary were complete, greedy counting would likely be 99%+ accurate.

---

- Production CLI and embedded vocab are on `main`.
- Full extraction pipeline described in the report exists in commit `96ace94`.

If you care about exact counts for billing-critical paths, use Anthropic's API.
If you care about fast, local context management, this is finally good enough.
