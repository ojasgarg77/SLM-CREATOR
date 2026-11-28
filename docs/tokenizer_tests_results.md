# Tokenizer Tests & Results

The test code lives in `tokenizer_core/src/tests.rs` (declared in `main.rs` with `#[cfg(test)] mod tests;`). It is not copied here, so there is only one version to keep up to date.

## How to run

```bash
cd tokenizer_core
cargo run --release                    # first: produces merges.bin, train.bin, val.bin
cargo test --release -- --nocapture    # then: runs the 3 tests
```

The tests read `merges.bin`, `train.bin` and `val.bin`. The first test trains and writes `merges.bin` if it is missing, and tests run in parallel, so on a clean checkout run `cargo run --release` first.

## Configuration these results are valid for

- Date: 2026-11-28
- `NET_MERGES = 8952`, vocabulary size 9,216 (256 bytes + 8 specials + 8,952 merges)
- Corpus: the current `dataset/arxiv_texts/`, split 95/5 by sorted file name
- Known at the time: the corpus contains `\r\n` line endings, abstracts contain raw LaTeX quotes, and BPE training saw the validation papers (see the README). **These numbers change when those are fixed and the tokenizer is retrained, so regenerate this file then.**

## What the tests check

| Test | What it checks |
|---|---|
| `test_tokenizer_effectiveness_and_tags` | Encode then decode returns the exact original text for a sample with all 8 specials, 7 edge cases and 10 whole papers. Each special ID appears exactly as many times as its tag string. All IDs are below the vocabulary size. |
| `test_train_and_val_bins` | File sizes are exactly 2 x the token count. All IDs are valid. `train.bin` starts with `[title]` (258). `val.bin` ends with `<|endoftext|>` (257) followed by the three newlines. |
| `verify_incremental_bpe` | On a toy corpus, the incremental pair-count updates pick the same winning pair as a full recount at each of 40 merges. |

## Results (3 passed, 0 failed, finished in 1.44 s)

```text
FOUND EXISTING merges.bin. SKIPPING BPE TRAINING.

LOADED 8952 MERGE RULES.
PASS | INCREMENTAL PAIR UPDATES MATCH FULL RECOUNT ACROSS 40 MERGES.
STARTING SAMPLE & STRUCTURAL TAG TESTS

SAMPLE: "[title] attention [abstract] neural networks [cite] [body] [section] intro [eq] $x=y$ [proof] done <|endoftext|>"
TOKEN IDS (27 tokens): [258, 1080, 32, 259, 609, 682, 32, 256, 32, 260, 32, 261, 921, 306, 32, 262, 32, 36, 120, 61, 121, 36, 32, 263, 3467, 32, 257]
PASS | toks= 8 | bytes= 62 | B/T=7.75 | "[cite][title][abstract][body][section][eq][proof]<|endoftext|>"
PASS | toks=29 | bytes= 63 | B/T=2.17 | "title] [title section] [eq <proof> <|endoftext my_cite_function"
PASS | toks=27 | bytes= 48 | B/T=1.78 | "[eq] $\\mathbf{W_{1}} + \\beta{x} = \\sum i$ [cite]"
PASS | toks=40 | bytes=130 | B/T=3.25 | "[title] transformer\n[abstract] scaling laws\n[body] [section] method\n\n[eq] $y = Wx$\n\n[proof] let $x \\in \\mathbb{R}^d$.<|endoftext|>"
PASS | toks=58 | bytes= 70 | B/T=1.21 | (unicode math / ligature case)
PASS | toks= 0 | bytes=  0 | B/T=0.00 | ""
PASS | toks= 5 | bytes=  7 | B/T=1.40 | (whitespace-only case)

TRAIN.BIN | 12445104 tokens | 24890208 bytes (2x check passed)
VAL.BIN   |   997753 tokens |  1995506 bytes (2x check passed)

VAL.BIN LAST 10 TOKEN IDS: [97, 1906, 613, 2367, 2334, 7371, 46, 301, 257, 3084]
VAL.BIN LAST 10 TOKENS DECODED: "a specific unsupported entity.\r\n\r\n<|endoftext|>\n\n\n"

FIRST 10 PAPERS: 489897 bytes -> 139784 tokens (3.50 bytes/token)
```

The first 200 tokens of `train.bin` decode to a paper that starts with `[title] end-to-end phoneme sequence recognition using convolutional neural networks` followed by `[abstract] ...`, as expected. That abstract also shows the raw LaTeX quote form (two backticks and two apostrophes) described in the README.

### Totals

| | Tokens | Bytes |
|---|---|---|
| `train.bin` | 12,445,104 | 24,890,208 |
| `val.bin` | 997,753 | 1,995,506 |
| Total | 13,442,857 | 26,885,714 |

Val is about 7.4% of the tokens although it is 5% of the papers. The data limit for the sizer, using train tokens only, is 4 x 12,445,104 / 20, about 2.49M parameters.

## What these results prove, and what they do not

**Proved**
- Encoding is lossless on the tested inputs.
- Special tags become single IDs, and look-alikes such as `title]`, `[eq` or `my_cite_function` do not.
- The `.bin` files are well-formed and agree with the document separator format at both ends.
- Incremental pair counting agrees with a full recount on the toy corpus.

**Not proved**
- That the merges are good. A round trip passes even with bad merges.
- That the middle of `train.bin` is right. Only its first 200 tokens were decoded.
- That the real 8,952-merge run is correct. The recount test uses a copy of the merge loop on a toy corpus, not `bpe()`.
- That the data is clean. The `\r\n` in the val tail passes because a lossless tokenizer reproduces whatever it is given.
- That bytes per token generalizes. The 3.50 figure comes from 10 papers the tokenizer trained on.

## Merge frequency curve 

Frequency of the winning pair at selected merges:

| Merge | Frequency |
|---|---|
| 400 | 11,121 |
| 2,000 | 1,273 |
| 4,000 | 409 |
| 8,000 | 106 |
| Last (8,951) | 84 |

About 84 x 4 epochs is roughly 330 sightings for the rarest tokens, a reasonable level. Re-measure after retraining.
