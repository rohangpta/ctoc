# Vocabulary Recovery: Re-checking Rejected Tokens with the Sandwich Method

## Background

The original extraction (documented in REPORT.md) discovered three baseline bugs
in the `count_tokens` API and introduced the "section sign sandwich" method to
normalize framing overhead across character types. After that fix, digit-starting
tokens were re-checked, recovering 1,006 tokens (Phase 2 in REPORT.md).

The report is silent on whether other character classes (space-prefixed,
punctuation-starting, etc.) were systematically re-checked after the sandwich
fix. The `checked` list in `vocab.json` contains 276,640 candidates that were
tested and classified as non-single-tokens — but an unknown fraction of those
may have been tested with the pre-fix method.

## What we found

### 2026-02-11T21:10:00Z — Initial error analysis

Built Python analysis tooling (`tools/find_missing_tokens.py`) that:
1. Greedy-tokenizes real files using the vocab.json vocabulary
2. Extracts n-grams of short tokens (likely over-segmentation zones)
3. Probes the most frequent n-grams against the `count_tokens` API using the
   sandwich method

Running on two files (ctoc.cc + REPORT.md, ~9K API tokens total), probing just
the top 100 most frequent candidates:

| Token | Freq | Greedy | API | In `checked`? |
|-------|------|--------|-----|---------------|
| `' \| '` | 30 | 2 | 1 | no |
| `' = '` | 20 | 2 | 1 | yes |
| `'())'` | 15 | 2 | 1 | yes |
| `'(),'` | 14 | 2 | 1 | yes |
| `'());'` | 14 | 2 | 1 | yes |
| `'"\`'` | 14 | 2 | 1 | yes |
| `' * '` | 13 | 2 | 1 | no |

**7 new single tokens confirmed.** 5 of 7 are in the `checked` (rejected) list.

### 2026-02-11T21:20:00Z — Manual verification

Manually verified all 7 using the sandwich method — all confirmed as single
tokens with sandwich_count=1. Sandwich baseline (§§) = 9.

The raw API method can't even test space-starting tokens (the API rejects
whitespace-only content with `"text content blocks must contain non-whitespace
text"`). This is a plausible mechanism for incorrect rejection of
space-prefixed multi-character tokens in the original extraction.

### 2026-02-11T21:35:00Z — Rate limit research

Confirmed from [token counting docs](https://platform.claude.com/docs/en/build-with-claude/token-counting)
that `count_tokens` has its own rate limits, separate from the Messages API.
Free to use, no per-call charge.

### 2026-02-11T21:38:00Z — HTTP transport benchmarking

The Anthropic Python SDK defaults to sync HTTP/1.1 via `httpx`. At ~198ms per
round-trip (52ms server-side processing + ~146ms network/TLS), serial throughput
is latency-bound at ~500 RPM — well below the Tier 2 rate limit of 2,000 RPM.

The `count_tokens` API supports HTTP/2 (confirmed via curl `--http2`). We added
`httpx[http2]` to the project dependencies and benchmarked async HTTP/2 with
concurrent requests vs the default sync client:

| Transport | 50 requests | Effective RPM | Avg per request |
|-----------|-------------|---------------|-----------------|
| Sync HTTP/1.1 (serial) | 6.92s | 434 RPM | 138ms |
| Async HTTP/2 (concurrent) | 0.28s | 10,883 RPM | 6ms |

**25x throughput improvement.** Rewrote `recheck_vocab.py` to use
`anthropic.AsyncAnthropic` with `httpx.AsyncClient(http2=True)` and a
semaphore-based concurrency limiter.

### 2026-02-11T21:42:00Z — Tier 2 confirmed, rate limit characterization

Confirmed Tier 2 access (2,000 RPM for `count_tokens`). Characterized the rate
limit behavior by firing 3,000 concurrent requests:

- 2,689 of 3,000 succeeded before 429s started (large token bucket burst)
- `retry-after: 1` (1 second backoff)
- `anthropic-ratelimit-requests-limit: 2000`
- `x-should-retry: true`
- Rate limit headers follow the same schema as the Messages API

The token bucket allows significant bursting — nearly the entire per-minute
allocation can be consumed in a single burst. For sustained throughput, our
async rate limiter throttles to ~2K RPM to avoid wasting time on 429 retries.

### 2026-02-11T21:44:00Z — Smoke test: early hit rate

Initial sync run (739 candidates, <=4 bytes): **168 hits (22.7%)**. After
switch to async HTTP/2, smoke test of 50 additional candidates: **14 hits
(28.0%)** at 1,872 RPM effective. Combined 789 probed, 182 hits (23.1%).

Hit rate varies by character class — control character pairs (0x00–0x1F) had
~70%+ hit rate; ASCII candidates are lower. Started full <=4 byte run
(63,691 candidates, est. ~32 min at 2K RPM).

### 2026-02-11T22:19:00Z — Re-check complete: <=4 byte candidates

Full async HTTP/2 re-check of all candidates with byte length 1-4:

| Metric | Value |
|--------|-------|
| Candidates probed | 62,902 |
| Sandwich hits (count == 1) | 10,793 (17.2%) |
| Already in verified | 10,086 |
| **Genuinely new tokens** | **707** |
| Errors | 0 |
| Wall time | 32.2 min |
| Effective throughput | 1,953 RPM |

**Important data quality note:** the `checked` list in vocab.json is not
"candidates that failed" — it's all candidates ever tested, including those
that passed. 36,460 of 36,495 verified tokens also appear in `checked`. So the
high "hit rate" was mostly re-confirming known tokens. The 707 genuinely new
tokens are the ones originally tested and rejected, now confirmed as single
tokens via the sandwich method.

New vocabulary total: 36,495 + 707 = **37,202 tokens** (1.9% increase).

Results checkpoint: `results/recheck_20260211T213911Z.jsonl`

### 2026-02-12T05:10:00Z — Accuracy measurement with extended vocabulary

Merged 707 recovered tokens into `vocab.json` and re-measured greedy accuracy on
ctoc.cc and REPORT.md using `tools/analyze_errors.py`:

| File | API tokens | Before (36,495) | After (37,202) | Improvement |
|------|-----------|-----------------|----------------|-------------|
| ctoc.cc | 4,719 | ~97% | **99.0%** (4,766 greedy) | ~+2pp |
| REPORT.md | 4,155 | ~97% | **98.4%** (4,224 greedy) | ~+1.5pp |
| **TOTAL** | **8,874** | ~97% | **98.7%** (8,990 greedy) | ~+1.7pp |

The 707 new tokens cut the error rate roughly in half on these files. Total
over-count dropped to +116 tokens across 8,874 API tokens.

Notably, the over-count is entirely in the safe direction — greedy always
overcounts (conservative), never undercounts. This is the correct failure mode
for budget enforcement.

### 2026-02-12T05:30:00Z — Re-check complete: 5-8 byte candidates

Full async HTTP/2 re-check of all candidates with byte length 5-8:

| Metric | Value |
|--------|-------|
| Candidates probed | 149,482 |
| Sandwich hits (count == 1) | 18,610 (12.4%) |
| Already in verified | 18,581 |
| **Genuinely new tokens** | **29** |
| Errors | 0 |
| Wall time | 77.4 min |
| Effective throughput | 1,932 RPM |

Dramatically fewer new tokens than the <=4 byte run (29 vs 707). The original
extraction already captured most 5-8 byte tokens correctly — the sandwich method
only recovers tokens that were misclassified due to baseline bugs.

The 29 new tokens break down as:
- Tab sequences: `\t` x 5-8 (4 tokens)
- Newline sequences: `\n` x 5-8, `\r\n` x 3-4 (7 tokens)
- Null byte sequence: `\x00` x 8 (1 token)
- Code punctuation: `("");`, `('../`, `()));`, `<>();`, `="../`, `...")` (6 tokens)
- Repeated chars: `%%%%%%%%`, `????????`, `^^^^^^^^`, `=-=-=-=-` (4 tokens)
- Path patterns: `../../` (1 token)
- HTML/markup: `...</`, `="#">` (2 tokens)
- Whitespace: `\r` + 7 spaces, ` Phase ` (2 tokens)
- Mixed control: `\r\r\n\r\r`, `\r\n\r\n\r` (2 tokens)

Updated vocabulary: 37,202 + 29 = **37,231 tokens**.

Updated accuracy:

| File | API tokens | After <=4B (37,202) | After <=8B (37,231) |
|------|-----------|--------------------|--------------------|
| ctoc.cc | 4,719 | 99.0% (+47) | **99.0%** (+47) |
| REPORT.md | 4,155 | 98.4% (+69) | **98.5%** (+63) |
| **TOTAL** | **8,874** | 98.7% (+116) | **98.8%** (+110) |

Marginal improvement — most of the recovered tokens are whitespace/control
sequences that don't appear in these test files. Impact would be larger on
tab-indented code or files with heavy `\r\n` line endings.

Results checkpoint: `results/recheck_20260211T222629Z.jsonl` (includes both
the initial 500 from the <=4B run overlap and 149,482 from the 5-8B run).

### 2026-02-12T07:26:00Z — Re-check complete: 9+ byte candidates

Final sweep of all candidates with byte length 9+:

| Metric | Value |
|--------|-------|
| Candidates probed | 62,967 |
| Sandwich hits (count == 1) | 7,750 (12.3%) |
| Already in verified | 7,738 |
| **Genuinely new tokens** | **12** |
| Errors | 0 |
| Wall time | 32.2 min |
| Effective throughput | 1,956 RPM |

All 12 new tokens are whitespace/control sequences (tab x 9-16, newline x 9-32,
`\r\n` x 4.5-8, `\r` + spaces) plus `../../../../`. Same pattern as the 5-8
byte range — the original extraction caught English/Unicode words correctly,
only whitespace and control chars leaked through the baseline bugs.

Updated vocabulary: 37,231 + 12 = **37,243 tokens**.

Results checkpoint: `results/recheck_20260211T235438Z.jsonl`

### Cumulative re-check summary (COMPLETE)

**Full sweep of the entire `checked` list is now done.**

| Byte range | Candidates | New tokens | Hit rate (genuine) | Wall time |
|------------|-----------|------------|-------------------|-----------|
| 1-4 bytes | 62,902 | 707 | 1.1% | 32.2 min |
| 5-8 bytes | 149,482 | 29 | 0.02% | 77.4 min |
| 9+ bytes | 62,967 | 12 | 0.02% | 32.2 min |
| **Total** | **275,351** | **748** | **0.27%** | **141.8 min** |

The full re-check recovered **748 tokens** from 275,351 candidates in ~2.4
hours at ~1,950 RPM (Tier 2, async HTTP/2). The vast majority of hits (97.3%)
were re-confirming tokens already in `verified` — the `checked` list is not a
list of failures, it's all candidates ever tested.

The 748 genuinely new tokens break down as:
- **<=4 bytes (707):** Mix of space-prefixed operators (`' = '`, `' * '`),
  code punctuation (`'())'`, `'());'`), and short control sequences
- **5-8 bytes (29):** Tab/newline sequences, repeated-char tokens, code patterns
- **9+ bytes (12):** Long whitespace sequences, `../../../../`

## Phase 2: New candidate generation

With the `checked` list fully swept, the next source of tokens is candidates
that were **never tested** in the original extraction. Three strategies:

1. **Case variants (18,200 candidates):** For each verified token, generate
   UPPER and Title case versions. BPE tokenizers typically train separate
   entries for `function`, `Function`, `FUNCTION`.
2. **Space-prefix variants (1,605 candidates):** 50% of verified tokens are
   space-prefixed (BPE word boundaries). Tokens that exist without space
   likely also exist with space prefix.
3. **tiktoken cross-reference (59,966 candidates):** Decode every token ID
   from cl100k_base (GPT-4) and o200k_base (GPT-4o), keep any string not
   already in verified or checked. This captures suffixed words, subword
   patterns, and Unicode tokens that other BPE tokenizers found but ctoc
   didn't test.

Total: **79,523 unique candidates** (~40 min at 2K RPM). All filtered against
both `verified` and `checked` to avoid re-probing anything already tested.

### 2026-02-12T07:40:00Z — New candidate probe started

Added `tiktoken>=0.8` to dependencies for cross-referencing. Built
`tools/generate_candidates.py` to generate and optionally probe candidates
from all three sources.

### 2026-02-12T08:30:00Z — New candidate probe complete

| Metric | Value |
|--------|-------|
| Candidates probed | 79,535 |
| Hits (confirmed single tokens) | 1,038 (1.3%) |
| Errors | 0 |
| Wall time | 41.1 min |
| Effective throughput | 1,935 RPM |

All 1,038 hits are genuinely new — never previously in verified or checked.

Hit rate by source (estimated from ordering):
- Case variants + space-prefix (~20K candidates): ~5% hit rate early
- tiktoken cross-reference (~60K candidates): ~0.5% hit rate

**Notable finds:**
- Title case proper nouns: `Afrika`, `Bergen`, `Cairo`, `Colonial`
- ALL-CAPS identifiers: `CMAKE`, `BASIS`, `CONTRACT`, `CONDITIONS`
- Space-prefixed variants: ` Citations`, ` Contributing`, ` Demographics`
- Code patterns from tiktoken: ` )}`, ` +:`, ` , `
- Control character + letter pairs: `\x02M`, `\x03K`, etc. (from tiktoken)

Updated vocabulary: 37,243 + 1,038 = **38,281 tokens** (4.9% increase from
original 36,495).

Non-hits (78,497) added to `checked` to prevent future re-probing.

Results checkpoint: `results/newcandidates_20260212T002949Z.jsonl`

### 2026-02-12T08:35:00Z — Expanded accuracy measurement

Measured accuracy across 7 files including all project source and documentation:

| File | API | Greedy | Efficiency | Delta |
|------|-----|--------|-----------|-------|
| ctoc.cc | 4,719 | 4,766 | 99.0% | +47 |
| REPORT.md | 4,155 | 4,218 | 98.5% | +63 |
| REPORT-ADDENDUM.md | 3,860 | 3,812 | **101.3%** | **-48** |
| analyze_errors.py | 3,608 | 3,706 | 97.4% | +98 |
| recheck_vocab.py | 3,512 | 3,617 | 97.1% | +105 |
| bench_http.py | 890 | 917 | 97.1% | +27 |
| generate_candidates.py | 2,689 | 2,781 | 96.7% | +92 |
| **TOTAL** | **23,433** | **23,817** | **98.4%** | **+384** |

**Key observations:**
- C++ code (99.0%) and prose (98.5%) are highest accuracy
- Python code (96.7-97.4%) is lower due to f-string interpolation, uppercase
  identifiers (`SANDWICH_CHAR`, `RESULTS_DIR`), and mixed string formatting
- **REPORT-ADDENDUM.md undercounts (101.3%)** — greedy finds shorter
  segmentations than BPE in 48 positions. This is the known behavior where
  greedy longest-match occasionally beats BPE's merge order (see REPORT.md
  Section 6). The markdown table-heavy content with numbers, percentages,
  and special characters triggers this. Undercounting is the dangerous
  direction for budget enforcement.

### Cumulative results

| Phase | Candidates | New tokens | Hit rate | Time |
|-------|-----------|------------|----------|------|
| Re-check <=4B | 62,902 | 707 | 1.1% | 32 min |
| Re-check 5-8B | 149,482 | 29 | 0.02% | 77 min |
| Re-check 9+B | 62,967 | 12 | 0.02% | 32 min |
| New: case + space + tiktoken | 79,535 | 1,038 | 1.3% | 41 min |
| **Total** | **354,886** | **1,786** | **0.50%** | **182 min** |

**Vocabulary growth: 36,495 → 38,281 (+4.9%)** in ~3 hours of probing.

## Phase 3: Keywords + Unicode + Emoji

### 2026-02-12T01:35:00Z — Phase 3 probe started

Generated 130,234 never-tested candidates from three sources using
`tools/generate_keyword_candidates.py`:

1. **TextMate grammar keywords (58,307 candidates):** Extracted keywords from
   176 shiki grammars plus curated keyword lists for Python, C++, JavaScript,
   Rust, Go, Java, TypeScript, and SQL. Variants: raw, space-prefixed,
   UPPER (<=8 chars), and Title case.
2. **Unicode block probing (67,988 candidates):** Systematic probing of common
   Unicode blocks: Latin Extended-A/B, Greek & Coptic, Cyrillic, CJK Unified
   Ideographs (subset), Arabic, Devanagari, Thai, Korean Hangul, Japanese
   Hiragana/Katakana, Mathematical Symbols, Box Drawing, Currency Symbols,
   and more. Raw + space-prefixed variants.
3. **Emoji candidates (4,046):** Emoticons, skin tone variants, ZWJ sequences,
   and flag sequences.

All candidates filtered against both `verified` and `checked` lists to avoid
re-probing.

### 2026-02-12T02:42:00Z — Phase 3 probe complete

| Metric | Value |
|--------|-------|
| Candidates probed | 130,234 |
| Hits (confirmed single tokens) | 79 (0.06%) |
| Errors | 0 |
| Wall time | 66.8 min |
| Effective throughput | 1,950 RPM |

All 79 hits are genuinely new — never previously in `verified`.

**Hit rate by source:** Keywords produced 0 new tokens (all were already covered
by Phase 2's tiktoken cross-reference and case variant generation). All 79 hits
came from the Unicode and emoji sections of the candidate list.

**Breakdown of 79 new tokens:**
- **English words (35):** `assumptions`, `canceled`, `chocolate`, `convenience`,
  `debugging`, `dockerfile`, `functionality`, `gitlab`, `hiding`, `ivory`,
  `mathematical`, `monetary`, `multiplication`, `notebooks`, `pascal`,
  `quarterly`, `synopsis`, `tomorrow`, and others — including space-prefixed
  and capitalized variants
- **Japanese hiragana, space-prefixed (20):** ` い`, ` う`, ` え`, ` か`, ` き`,
  ` く`, ` け`, ` し`, ` す`, ` た`, ` て`, ` で`, ` び`, ` み`, ` む`, ` め`,
  ` も`, ` や`, ` り`, ` る`
- **Unicode whitespace, space-prefixed (13):** EN QUAD through HAIR SPACE
  (U+2000–U+200A), PARAGRAPH SEPARATOR (U+2029), NARROW NO-BREAK SPACE
  (U+202F), MEDIUM MATHEMATICAL SPACE (U+205F)
- **Devanagari digits (2):** ` १`, ` २`
- **Fullwidth punctuation/digits (2):** ` －`, ` １`
- **Cyrillic (1):** ` ѝ`
- **Other (6):** `K` (Kelvin sign U+212A), `·` (middle dot), `;` (fullwidth
  semicolon) — raw and space-prefixed variants, plus CJK `継`

Updated vocabulary: 38,281 + 79 = **38,360 tokens**.

Non-hits (130,155) added to `checked` to prevent future re-probing.

Results checkpoint: `results/keywords_20260212T013535Z.jsonl`

### 2026-02-12T02:45:00Z — Expanded accuracy measurement

Re-measured greedy accuracy across 7 files with 38,360-token vocabulary:

| File | API | Greedy | Efficiency | Delta |
|------|-----|--------|-----------|-------|
| ctoc.cc | 4,719 | 4,766 | 99.0% | +47 |
| REPORT.md | 4,155 | 4,218 | 98.5% | +63 |
| REPORT-ADDENDUM.md | 5,014 | 4,961 | **101.1%** | **-53** |
| analyze_errors.py | 3,608 | 3,706 | 97.4% | +98 |
| recheck_vocab.py | 3,512 | 3,617 | 97.1% | +105 |
| bench_http.py | 890 | 917 | 97.1% | +27 |
| generate_candidates.py | 2,689 | 2,781 | 96.7% | +92 |
| **TOTAL** | **24,587** | **24,966** | **98.5%** | **+379** |

Accuracy held steady at 98.5% (marginal improvement from 98.4%). The Phase 3
tokens are mostly Unicode/CJK — minimal impact on English-heavy test files.

### 2026-02-12T03:30:00Z — Undercount analysis: it's the tables

Investigated the persistent undercounting on REPORT-ADDENDUM.md (101.1%, greedy
produces *fewer* tokens than the API). This is the dangerous direction for
budget enforcement — undercounting would allow content that's actually over-budget.

**Root cause: BPE merge order divergence on markdown table syntax.**

Chunked the file into 20-line blocks and counted each via API vs greedy. Found
13 undercount zones, all concentrated in markdown table regions. Drilled into
the worst zones line by line. Key findings:

1. **Every individual greedy token verifies as a single token** via the sandwich
   method. The vocabulary is correct — this is not a missing-token problem.

2. **Undercounting is context-dependent BPE merge order.** BPE follows a learned
   merge priority table, not longest-match. In table rows like
   `| 62,902 | 707 | 1.1% |`, greedy grabs long tokens (e.g., `62,902` as
   fewer greedy tokens) that BPE would split differently based on merge history.
   Pipes, alignment spaces, and short digit/punctuation tokens interact in ways
   that greedy handles differently than BPE's priority-ordered merges.

3. **The merge table cannot be recovered from the API.** With ~38K merges, pairwise
   disambiguation would require millions of API calls. Even partial recovery
   would be model-specific and invalidated by the next model release.

4. **The undercounting grew as we added tables to this file, not as we added
   tokens to the vocabulary.** Proof: all other files' accuracy was stable across
   all three phases:

   | File | After Phase 1 (37,202) | After Phase 2 (38,281) | After Phase 3 (38,360) |
   |------|----------------------|----------------------|----------------------|
   | ctoc.cc | 99.0% | 99.0% | 99.0% |
   | REPORT.md | 98.4% | 98.5% | 98.5% |
   | REPORT-ADDENDUM.md | — | 101.3% (-48) | 101.1% (-53) |

   The addendum's delta moved from -48 to -53, but the only change to the file
   between measurements was adding more results tables.

**Practical mitigation for downstream consumers (e.g., bito-lint):** Since the
undercounting is specific to markdown table syntax, applications with markdown
parsing can decompose tables before counting: count table structure (pipes,
dashes, alignment padding) exactly, and greedy-tokenize cell contents
individually. This avoids the pathological cross-boundary merge interactions
while keeping accurate counts on the content that matters for budget enforcement.

### Cumulative results (all phases)

| Phase | Candidates | New tokens | Hit rate | Time |
|-------|-----------|------------|----------|------|
| Re-check <=4B | 62,902 | 707 | 1.1% | 32 min |
| Re-check 5-8B | 149,482 | 29 | 0.02% | 77 min |
| Re-check 9+B | 62,967 | 12 | 0.02% | 32 min |
| New: case + space + tiktoken | 79,535 | 1,038 | 1.3% | 41 min |
| New: keywords + unicode + emoji | 130,234 | 79 | 0.06% | 67 min |
| **Total** | **485,120** | **1,865** | **0.38%** | **249 min** |

**Vocabulary growth: 36,495 → 38,360 (+5.1%)** in ~4.2 hours of probing.

**Total checked candidates: 484,544** (all probed candidates, whether hits or
misses, preventing future redundant API calls).

## Tooling

- `tools/analyze_errors.py` — error analysis: greedy vs API on real files
- `tools/find_missing_tokens.py` — n-gram probing to discover missing tokens
- `tools/recheck_vocab.py` — async HTTP/2 re-probe of `checked` list with sandwich method; JSONL checkpoint for stop/resume
- `tools/generate_candidates.py` — new candidate generation from case variants, space-prefixes, and tiktoken cross-reference; optional direct probing
- `tools/bench_http.py` — benchmark sync HTTP/1.1 vs async HTTP/2 throughput
- Python environment managed by `uv` (see `pyproject.toml`); requires `httpx[http2]`, `tiktoken` for candidate generation
