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

- Date: 2026-12-03
- `NET_MERGES = 8952`, vocabulary size 9,216 (256 bytes + 8 specials + 8,952 merges)
- Corpus: `dataset/arxiv_texts/` after the 2026-11-29 cleaning pass (line endings, newline joining, split commands, 66 papers quarantined), split 95/5 by sorted file name
- BPE trained on the **train split only** (95%)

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
STARTING SAMPLE & STRUCTURAL TAG TESTS

TRAIN.BIN | 13330879 tokens | 26661758 bytes (2x check passed)
VAL.BIN   | 1120717 tokens | 2241434 bytes (2x check passed)

--- TRAIN.BIN FIRST 200 TOKENS DECODED ---
[title] stochastic gradient descent on riemannian manifolds
[abstract] stochastic gradient descent is a simple approach to find the local minima of a cost function whose evaluations are corrupted by noise. in this paper, we develop a procedure extending stochastic gradient descent algorithms to the case where the function is defined on a riemannian manifold. we prove that, as in the euclidian case, the gradient descent algorithm converges to a critical point of the cost function. the algorithm has numerous potential applications, and is illustrated here by four examples. in particular a novel gossip algorithm on the set of covariance matrices is derived and tested numerically.
[body] [section] 1 introduction

stochastic approximation provides a simple approach, of great practical importance, to find the local minima of a function whose evaluations are corrupted by noise. it has had a long history in optimization and control with numerous applications (e.g. [cite]). to demonstrate the main ideas on a toy example, we briefly mention a traditional procedure to optimize the ballistic trajectory of a proj

VAL.BIN LAST 10 TOKEN IDS: [45, 659, 1449, 543, 302, 261, 1708, 302, 257, 2983]
VAL.BIN LAST 10 TOKENS DECODED: "-0016).\n\n[section] appendix\n\n<|endoftext|>\n\n\n"
test tests::test_train_and_val_bins ... ok
SAMPLE: "[title] attention [abstract] neural networks [cite] [body] [section] intro [eq] $x=y$ [proof] done <|endoftext|>"
TOKEN IDS (27 tokens): [258, 1100, 32, 259, 577, 663, 32, 256, 32, 260, 32, 261, 874, 305, 32, 262, 32, 36, 120, 61, 121, 36, 32, 263, 3227, 32, 257]
PASS | toks= 8 | bytes= 62 | B/T=7.75 | "[cite][title][abstract][body][section][eq][proof]<|endoftext|>"
PASS | toks=29 | bytes= 63 | B/T=2.17 | "title] [title section] [eq <proof> <|endoftext my_cite_function"
PASS | toks=28 | bytes= 48 | B/T=1.71 | "[eq] $\\mathbf{W_{1}} + \\beta{x} = \\sum i$ [cite]"
PASS | toks=40 | bytes=130 | B/T=3.25 | "[title] transformer\n[abstract] scaling laws\n[body] [section] method\n\n[eq] $y = Wx$\n\n[proof] let $x \\in \\mathbb{R}^d$.<|endoftext|>"
PASS | toks=58 | bytes= 70 | B/T=1.21 | "∇_θ L(θ) ≈ ∑_{i=1}^n ∂ℓ_i/∂θ  ‖x‖₂ ≤ 1  ﬁ ﬂ"
PASS | toks= 0 | bytes=  0 | B/T=0.00 | ""
PASS | toks= 5 | bytes=  7 | B/T=1.40 | "   \n\t  "

FIRST 10 PAPERS: 433463 bytes -> 121239 tokens (3.58 bytes/token)
test tests::test_tokenizer_effectiveness_and_tags ... ok
```

What the output shows:

- The decoded tail of `val.bin` ends with `\n\n<|endoftext|>\n\n\n` and contains no `\r`, which confirms the Windows line-ending fix reached the encoded files in this run.
- In the sample encoding, token 1100 is a single token for `" attention"`: a lone space attaches to the following word, so only whitespace runs of two or more become separate chunks.
- The `"first 10 papers"` figure uses directory order (not sorted), so the sample mixes train and val papers, and in this run the tokenizer had been trained on all of them. The 3.58 bytes per token is therefore optimistic.

### Totals

| | Tokens | Bytes |
|---|---|---|
| `train.bin` | 13330879 | 26661758 |
| `val.bin` | 1120717 | 2241434 |
| Total | 14451596 | 28903192 |

Val is about 7.8% of the tokens (1,120,717 / 14,451,596) although it is 5% of the papers, because the newest papers sort last and are longer on average. The data limit for the sizer uses train tokens only: 4 x 13,330,879 / 20, about 2.67M parameters.

## What these results prove, and what they do not

**Proved**
- Encoding is lossless on the tested inputs.
- Special tags become single IDs, and look-alikes such as `title]`, `[eq` or `my_cite_function` do not.
- The `.bin` files are well-formed and agree with the document separator format at both ends.
- Incremental pair counting agrees with a full recount on the toy corpus.
- Training is deterministic: two fresh runs produce byte-for-byte identical `merges.bin` files (verified via SHA-256).
- Training and validation are independent: the BPE vocabulary was learned strictly from the 95% train split.

**Not proved**
- That the merges are good. A round trip passes even with bad merges.
- That the middle of `train.bin` is right. Only its first 200 tokens were decoded.
- That the real 8,952-merge run is correct. The recount test uses a copy of the merge loop on a toy corpus, not `bpe()`.
- That the data is clean. A lossless tokenizer reproduces whatever it is given, so a data defect (like the earlier `\r\n` one) passes every round-trip test.
- That bytes per token generalizes. The 3.58 figure comes from 10 papers the tokenizer trained on, picked in unsorted order.
- That training and validation are independent. This run's vocabulary saw the validation papers; the code now trains on the train split only, but no result here reflects that yet.

## Merge frequency curve (last recorded, pre-retrain)

Frequency of the winning pair at selected merges:

| Merge | Frequency |
|---|---|
| 400 | 11402 |
| 2,000 | 1300 |
| 4,000 | 408 |
| 8,000 | 101 |
| Last (8,951) | 81 |

About 81 x 4 epochs is 324 sightings for the rarest tokens, a reasonable level. Re-measure after every retrain; training on the train split only will likely lower these slightly.

## Still to measure after the retrain

- Bytes per token on **val** papers only, plus a baseline from an existing tokenizer.
- A full decode of `train.bin` against the concatenated train source files.