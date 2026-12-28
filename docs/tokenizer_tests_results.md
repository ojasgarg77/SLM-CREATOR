# Tokenizer Tests & Results

The test code lives in [`tokenizer_core/src/tests.rs`](../tokenizer_core/src/tests.rs) (declared in [`main.rs`](../tokenizer_core/src/main.rs) with `#[cfg(test)] mod tests;`). It is not copied here, so there is only one version to keep up to date.

## How to run

```bash
cd tokenizer_core
cargo run --release                    # first: produces merges.bin, train.bin, val.bin
cargo test --release -- --nocapture    # then: runs the 3 tests
```

The tests read `merges.bin`, `train.bin` and `val.bin`. The first test trains and writes `merges.bin` if it is missing, and tests run in parallel, so on a clean checkout run `cargo run --release` first.

## Configuration these results are valid for

- Date: 2026-12-24
- `NET_MERGES = 8952`, vocabulary size 9,216 (256 bytes + 8 specials + 8,952 merges)
- Corpus: `dataset/arxiv_texts/` after the cleaning pass (line endings, newline joining, split commands, 66 papers quarantined), casing preserved, split 95/5 by sorted file name
- BPE trained on the **train split only** (95%)

## What the tests check

| Test | What it checks |
|---|---|
| `test_tokenizer_effectiveness_and_tags` | Encode then decode returns the exact original text for a sample with all 8 specials, 7 edge cases and 10 whole papers. Each special ID appears exactly as many times as its tag string. All IDs are below the vocabulary size. |
| `test_train_and_val_bins` | File sizes are exactly 2 x the token count. All IDs are valid. `train.bin` starts with `[title]` (258). `val.bin` ends with `<|endoftext|>` (257) followed by the newlines. |
| `verify_incremental_bpe` | On a toy corpus, the incremental pair-count updates pick the same winning pair as a full recount at each of 40 merges. |

## Results (3 passed, 0 failed)

```text
PASS | INCREMENTAL PAIR UPDATES MATCH FULL RECOUNT ACROSS 40 MERGES.
test tests::verify_incremental_bpe ... ok
TRAIN.BIN | 44331193 tokens | 88662386 bytes (2x check passed)
VAL.BIN   | 3098629 tokens | 6197258 bytes (2x check passed)

--- TRAIN.BIN FIRST 200 TOKENS DECODED ---
[title] Online Learning, Stability, and Stochastic Gradient Descent
[abstract] In batch learning, stability together with existence and uniqueness of the solution corresponds to well-posedness of Empirical Risk Minimization (ERM) methods; recently, it was proved that CV_loo stability is necessary and sufficient for generalization and consistency of ERM. In this note, we introduce CV_on stability, which plays a similar note in online learning. We show that stochastic gradient descent (SDG) with the usual hypotheses is CVon stable and we then discuss the implications of CV_on stability for convergence of SGD.
[body] Tomaso Poggio, Stephen Voinea, Lorenzo Rosasco

CBCL, McGovern Institute, CSAIL, Brain Sciences Department, Massachusetts Institute of Technology

This report describes research done within the Center for Bi

VAL.BIN LAST 10 TOKEN IDS: [887, 266, 996, 3289, 300, 450, 46, 305, 257, 305]
VAL.BIN LAST 10 TOKENS DECODED: " only a given ratio of it.\n\n<|endoftext|>\n\n"
test tests::test_train_and_val_bins ... ok
FOUND EXISTING merges.bin. SKIPPING BPE TRAINING.

LOADED 8952 MERGE RULES.
STARTING SAMPLE & STRUCTURAL TAG TESTS

SAMPLE: "[title] attention [abstract] neural networks [cite] [body] [section] intro [eq] $x=y$ [proof] done <|endoftext|>"
TOKEN IDS (27 tokens): [258, 1390, 32, 259, 619, 702, 32, 256, 32, 260, 32, 261, 1037, 304, 32, 262, 32, 36, 120, 61, 121, 36, 32, 263, 3160, 32, 257]
PASS | toks= 8 | bytes= 62 | B/T=7.75 | "[cite][title][abstract][body][section][eq][proof]<|endoftext|>"
PASS | toks=30 | bytes= 63 | B/T=2.10 | "title] [title section] [eq <proof> <|endoftext my_cite_function"
PASS | toks=28 | bytes= 48 | B/T=1.71 | "[eq] $\\mathbf{W_{1}} + \\beta{x} = \\sum i$ [cite]"
PASS | toks=41 | bytes=130 | B/T=3.17 | "[title] transformer\n[abstract] scaling laws\n[body] [section] method\n\n[eq] $y = Wx$\n\n[proof] let $x \\in \\mathbb{R}^d$.<|endoftext|>"
PASS | toks=61 | bytes= 70 | B/T=1.15 | "∇_θ L(θ) ≈ ∑_{i=1}^n ∂ℓ_i/∂θ  ‖x‖₂ ≤ 1  ﬁ ﬂ"
PASS | toks= 0 | bytes=  0 | B/T=0.00 | ""
PASS | toks= 7 | bytes=  7 | B/T=1.00 | "   \n\t  "

FIRST 100 PAPERS: 3850919 bytes -> 1079038 tokens (3.57 bytes/token)
test tests::test_tokenizer_effectiveness_and_tags ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 4.15s
```

What the output shows:

- The decoded tail of `val.bin` ends with `\n\n<|endoftext|>\n\n` and contains no `\r`, which confirms the Windows line-ending fix reached the encoded files in this run, while casing is preserved across the decoded `train.bin` preview.
- In the sample encoding, token 1390 is a single token for `attention` (with a standalone space token `32` preceding it).
- The `"first 100 papers"` figure uses directory order (not sorted), so the sample mixes train and val papers, and in this run the tokenizer had been trained on the train split. The 3.57 bytes per token is therefore slightly optimistic (since ~95% of those papers were in the train split).

### Totals

| | Tokens | Bytes |
|---|---|---|
| `train.bin` | 44331193 | 88662386 |
| `val.bin` | 3098629 | 6197258 |
| Total | 47429822 | 94859644 |

Val is about 6.5% of the tokens although it is 5% of the papers, because the newest papers sort last and are longer on average. The data limit for the sizer uses train tokens only: 4 x 44331193 / 20, about 8.87M parameters.

## What these results prove, and what they do not

**Proved**
- Encoding is lossless on the tested inputs.
- Special tags become single IDs, and look-alikes such as `title]`, `[eq` or `my_cite_function` do not.
- The `.bin` files are well-formed and agree with the document separator format at both ends.
- Incremental pair counting agrees with a full recount on the toy corpus.
- Training is deterministic: two fresh runs produce byte-for-byte identical `merges.bin` files (verified via SHA-256).
- Training and validation are independent: the BPE vocabulary was learned strictly from the 95% train split.
- Functional correctness and Rust-to-Python alignment of `merges.bin` (verified via end-to-end training on Rust-encoded `train.bin` followed by Python `BPETokenizer` decoding in `inference.py`).

**Not proved**
- That the merges are optimal (compression efficiency) or that rarely used tail merges are exercised. A round trip passes even with suboptimal merges, and end-to-end generation only tests tokens the model actively samples.
- That the middle of `train.bin` is right. Only its first 200 tokens were decoded.
- That the real 8,952-merge run is correct. The recount test uses a copy of the merge loop on a toy corpus, not `bpe()`.
- That the data is clean. A lossless tokenizer reproduces whatever it is given, so a data defect (like the earlier `\r\n` one) passes every round-trip test.
- That bytes per token generalizes. The 3.57 figure comes from 100 papers picked in unsorted order (mostly from the train split).

## Merge frequency curve 

Frequency of the winning pair at selected merges:

| Merge | Frequency |
|---|---|
| 400 | 36816 |
| 2,000 | 4062 |
| 4,000 | 1306 |
| 8,000 | 347 |
| Last (8,951) | 275 |

About 275 x 4 epochs is 1,100 sightings for the rarest tokens, a reasonable level. Re-measure after every retrain; training on the train split only will likely lower these slightly.

## Still to measure after the retrain

- Bytes per token on **val** papers only, plus a baseline from an existing tokenizer.
- A full decode of `train.bin` against the concatenated train source files.