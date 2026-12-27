# Decisions log

Decisions, dropped ideas, and verified fixes, with the reasoning and known limits. Git stores the diff; this file stores the why.

**Newest entries come first.**

| Status | Meaning |
|---|---|
| ✅ Done | Implemented or settled |
| ⚠️ Partly done | Main part finished, something remains |
| 🔧 Open | Not done, or no result recorded |
| 🔁 Superseded | Replaced by a later decision |

## Still open

**Model and training**
- Compare SwiGLU with the GELU MLP (2026-12-08)
- Treat the 4-epoch rule as tunable (2026-11-29)

**Tokenizer**
- Choose pure Python or Rust bindings for inference (2026-12-15)
- Test the real `bpe()` loop, compression efficiency and rare merges (2026-11-21)
- Parallelise BPE training with `rayon` (2026-11-26)
- Derive the regexes and test tables from `SPECIAL_TOKENS` (2026-11-21)

**Data and pipeline**
- Settle paper licensing (2026-10-25)
- Decide how to treat equation mentions such as "Eq. 2" (2026-10-25)
- Test the table rule on more papers (2026-10-25)
- Check where the `\dot sc` stray space comes from (2026-11-29)
- Add tests for the math cleaning functions (2026-11-21)
- Add a batching test (2026-12-06)
- Finish specialization matching options 2 and 4 (2026-12-27)

---

## 2026-12-27

- ⚠️ Partly done: **Started implementing `specialization_matching/` (`dataset_matcher.py`, `choose_own.py`, and `datasets.json`), fulfilling the initial project pitch beyond the v1 arXiv-only scope.**
  - **Reason:** Delivers on the core project promise of matching a user's domain specialization to the right training corpus rather than locking the pipeline to neural-network arXiv papers. `dataset_matcher.py` introduces four explicit dataset workflows (`1. AR5IV` wired to `download_arxiv_text.py`, `2. OWN_CHOICE` for local `.txt` files, `3. PICK_OWN` wired to `choose_own.py`, and `4. API_USE` with `NVIDIA_ROUTING_MODELS` tiers configured for LLM-assisted dataset discovery).
  - **Status note:** Options 2 and 4 are still being connected (see README).

- ✅ Done: **Built `choose_own.py` as a zero-dependency, OSINT-inspired CLI catalog browser over `datasets.json`.**
  - **Reason:** Modeled after lightweight OSINT terminal reconnaissance tools—featuring hierarchical tree navigation (`ROOT ──▶ category ──▶ dataset`), instant `/<term>` pivoting across category names, dataset IDs, and licenses, and single-key actions to open links (`o`) or copy IDs (`c`), URLs (`u`), and `huggingface-cli` commands (`d`) directly to the OS clipboard (`clip`, `pbcopy`, `wl-copy`/`xclip`/`xsel`) using only Python's standard library.

## 2026-12-25

- ✅ Done: **Calibrated `sizer_core` efficiency factor from `0.30` (placeholder) to `0.23`.**
  - **Reason:** Derived empirically from the v1 RTX 3050 GPU training run (`~89.5k` tokens/sec at `7.08M` parameters = `~3.80 TFLOPS` achieved vs. `16.6 TFLOPS` sustained matmul benchmark). With `44,331,193` train tokens, `sizer_core`'s data limit sits at `~8.87M` parameters (`4 × 44,331,193 / 20`).

- ✅ Done: **Scaled v2 architecture by depth (`d_model = 256, n_layers = 12, n_heads = 8`, `~11.81M` parameters) rather than widening `d_model` or increasing `n_heads`.**
  - **Reason:** Because `sizer_core` optimizes for compute efficiency rather than minimum validation loss on a fixed corpus, scaling beyond the `8.87M` data limit to `~11.81M` parameters (`~15.0` tokens/param across 4 epochs) targets lower `val_bpb` and stronger multi-step reasoning. Keeping `d_model = 256` (`9.45M` non-embedding parameters) avoids spending a disproportionate share of the budget on the `9,216 × d_model` embedding table, preserves `head_dim = 32` for RoPE frequency resolution and Ampere Tensor Core alignment, and directly addresses the shallow phrase-tracking limits observed in v1 samples.

- ✅ Done: **Added GPT-2 residual output projection scaling (`std = 0.02 / sqrt(2 * n_layers)`) in `model.py`.**
  - **Reason:** Across `12` Transformer blocks (`24` residual additions via `out_proj` and `contraction_layer`), unscaled $\mathcal{N}(0, 0.02)$ initialization lets residual stream variance grow linearly with depth. Scaling those two projection layers keeps initial residual variance normalized from step 0.

- ✅ Done: **Updated v2 `TrainConfig` (`max_steps = 5400`, `warmup_steps = 250`, `max_learning_rate = 5e-4`, `eval_interval = 300`, `eval_iters = 40`) and added automatic checkpoint archiving (`archive_old_checkpoint`) in `train.py`.**
  - **Reason:** `5,400` steps at `32,768` tokens/step covers ~4.0 epochs (`176.9M` tokens) of the `44.33M`-token corpus; slightly lower peak LR (`5e-4`) and longer warmup (`250` steps) stabilize the deeper 12-layer stack; `eval_iters = 40` reduces validation noise across the `3.10M`-token `val.bin`; and `archive_old_checkpoint` renames any existing `best_model.pt` (`best_model_old1.pt`, `best_model_old2.pt`, ...) at startup so previous runs are never overwritten.
  - **Status note:** **Correction:** the run used `block_size = 768`, so each step was `49,152` tokens, not `32,768`. `5,400` steps gave `265.4M` tokens (about 6 epochs), so the "about 4 epochs" figures on 2026-12-25 are too low. The function in `train.py` is named `archive_old_models`.

- ✅ Done: **Implemented sign-aware `repetition_penalty` in `inference.py` (`sample_next_token` + `generate`) and archived expanded v1 samples in `docs/samples.md`.**
  - **Reason:** Applies `torch.where(score < 0, score * penalty, score / penalty)` across deduplicated prompt + generated token IDs (`seen_ids`) prior to temperature scaling, eliminating phrase loops (`"attention mechanism"`) and equation tautologies on small-model generations.

## 2026-12-24

- ✅ Done: **Decision:** Kept casing-preserved byte-level BPE (`NET_MERGES = 8,952`, vocabulary size `9,216`, IDs `0–9215`) instead of lowercasing the corpus, avoiding permanent loss of math/LaTeX and acronym distinctions (`\Delta` vs. `\delta`, scalar vs. matrix notation, `US` vs. `us`).

- ✅ Done: **Merge-count evaluation:** Reviewed `8,952` vs. `16,120` (and midpoint `12,536`); confirmed that the ~2× dataset jump (`44,331,193` train tokens vs. earlier `22,648,574`) drives training-time scaling far more than merge count, and `8,952` remains the cleanest efficiency choice for v1 on the 6 GB RTX 3050.

- ✅ Done: **Data pipeline & cleanup changes (`download_arxiv_text.py`, `math_cleaner.py`):**
  - Replaced `LIGATURE_AND_UNICODE_DICTIONARY` with a slimmer `UNICODE_TABLE` (dropping ligature expansions like `ff`/`fi`/`fl`/`ffi`/`ffl`/`st`/`IJ`, `...` ellipsis mapping, and NBSP/thin-space mappings) due to these being covered by unicodedata and switched `process_prose_nodes` to a cached ASCII/parent check (`_inside_math_or_script`)
  - Moved `clean_latex` into `math_cleaner.py` (with `FONT_SWITCH_RE` and `@lru_cache(maxsize=50_000)`) and simplified `clean_math_output` (removing `replaced_nodes` tracking and the `fallback_text.startswith("$") and fallback_text.endswith("$")` branch)
  - Added `collapse_boilerplate_runs` to collapse 10+ consecutive repeated non-word/non-space/non-`$` runs in both `clean_paper_text` and `normalize_metadata`
  - Refactored HTML extraction and quarantine checks into `extract_paper`, `find_quarantine_reason`, and `write_atomic`, and added `skip_count` support to `download_txt_arxiv`
  - Lowered `arxiv.Client` `page_size` from `500` to `300`, removed redundant per-file `mkdir` calls, and shortened the post-paper sleep to `REQUEST_GAP_S = 2` via `next_request_at` pacing (dropping the extra sleep after quarantined papers)

## 2026-12-22 (session ran past midnight)

- ✅ Done: **Switched `download_arxiv_text.py` from full lowercasing to preserving original casing across prose and math (superseding the `2026-12-01` lowercase decision).**
  - **Reason:** Preserves mathematical distinctions (`\Delta` vs. `\delta`, scalar $x$ vs. matrix $X$) and aligns arXiv text casing with mixed-case Python source code (`nn.Module`, `CamelCase` classes) planned for the 100M-token v2 corpus.

- ✅ Done: **Added `generate.py` interactive REPL runner and archived v1 baseline outputs in `docs/samples.md` (completing the `2026-12-15` split).**
  - **Reason:** Keeps terminal input/streaming loops out of `inference.py` and preserves reproducible v1 (`7.08M` parameter, `1.1590` val BPB) generation benchmarks before adding repetition penalties and scaling to v2.4

## 2026-12-18

- ✅ Done: **Extracted LaTeX math cleanup into `math_cleaner.py` backed by `pylatexenc` macro validation (`get_default_latex_context_db`).**
  - **Reason:** Replaces brittle hardcoded regex tables (`SPLIT_COMMANDS`, `GLUED_STYLE_RE`) with database-verified macro splitting/joining (`_merge_if_valid_macro`, `_split_if_glued_macro` for `GLUE_PRONE_MACROS` and camelCase boundaries), `\ldot s` -> `\ldots` repair, `\boldmath` stripping, and standardized math operator/subscript spacing (`_^`, `=`, `<`, `>`, `+`), while preserving `\text{...}` wrappers.

- ✅ Done: **Hardened `download_arxiv_text.py` with explicit Unicode/ligature mapping, nested `[eq]` extraction, and stricter quarantine gates.**
  - **Reason:** Maps typographic ligatures, dashes, quotes, and thin/zero-width spaces via `LIGATURE_AND_UNICODE_DICTIONARY` before lowercasing, extracts display equations nested inside `ltx_p` paragraphs into standalone `[eq]` blocks, skips already-quarantined IDs, and raises partial-conversion thresholds (`> 1500` chars, `>= 2` sections, `>= 8` blocks) to keep truncated conversions out of `dataset/arxiv_texts/`.

- ✅ Done: **Used heavy AI assistance specifically for HTML/LaTeX edge-case rules in `download_arxiv_text.py` and `math_cleaner.py`.**
  - **Reason:** While the core scraping, parsing, and cleanup pipeline is handwritten, offloading brittle edge-case regexes, Unicode normalization tables, and `pylatexenc` macro validation rules keeps hands-on effort focused on core systems and ML engineering.

## 2026-12-17

- ✅ Done: **Tuned `TrainConfig` micro-batching to `batch_size = 32` with `grad_accum_steps = 2` for the v1 RTX 3050 run.**
  - **Reason:** Doubles per-microbatch GPU utilization (~3.3 GB / 6 GB VRAM, 98–100% compute, ~89.5k tokens/sec) while preserving the exact `64`-sequence (`32,768`-token) effective batch size and `2,400`-step schedule.

- ✅ Done: **Tracked an empty `dataset/arxiv_texts/` directory in Git via an internal `.gitignore` (`*` + `!.gitignore`) rather than ignoring the folder itself.**
  - **Reason:** Git does not track empty directories; keeping a `.gitignore` inside `dataset/arxiv_texts/` ensures fresh clones already have the expected folder layout without requiring `mkdir`, while all downstream scripts (`tokenizer_core`, `dataset_reader.py`) filter strictly for `.txt` files and safely ignore `.gitignore`.

- ✅ Done: **Switched Windows dependency management to `uv --torch-backend=auto` and Rust compilation to `stable-x86_64-pc-windows-gnu`.**
  - **Reason:** Prevents PyPI from defaulting to CPU-only PyTorch wheels on Windows and avoids installing the ~6 GB MSVC Build Tools (`link.exe`) by using Rust's self-contained GNU linker.

- ✅ Done: **End-to-end generation (`inference.py`) confirmed functional correctness and Rust-to-Python alignment of `merges.bin`.**
  - **Reason:** Generating coherent English prose, LaTeX math, and `[cite]` tokens from weights trained on Rust-encoded `train.bin` and decoded by Python `BPETokenizer` proves the merge tree, byte reconstruction, and special-token IDs are functionally valid and aligned across both implementations (leaving only compression optimality / rare tail merges unverified).

## 2026-12-15

- ✅ Done: **Added backward-compatible KV-cache support (`kv_cache` and `start_pos`) to `model.py`.**
  - **Reason:** Avoids $O(T^2)$ redundant key/value recomputation during autoregressive decoding by caching per-layer `(k, v)` tensors and slicing RoPE `cos`/`sin` at `start_pos`, while keeping `kv_cache=None` as the default so `train.py` runs unchanged.

- ✅ Done: **Split inference into `inference.py` (core engine) and `generate.py` (user-facing CLI runner).**
  - **Reason:** Keeps reusable model loading, tokenization, sampling, and streaming generation decoupled from terminal I/O and CLI flags so the engine can be imported cleanly into future evaluation or UI scripts.

- 🔧 Open: **Tokenizer integration in `inference.py` — Open Decision (Pure Python `BPETokenizer` vs. PyO3/`maturin` Rust bindings):**
  - **Current prototype:** Standalone Python `BPETokenizer` reading `tokenizer_core/merges.bin` via `struct` and `regex`.
    - *Pros:* Zero build step, no Rust toolchain required at inference time, and trivial cross-platform portability (`pip install torch regex`).
    - *Cons:* Duplicates regex/merge logic from `tokenizer_core/src/main.rs` and runs an $O(N^2)$ Python merge loop during prompt encoding.
  - **Alternative under consideration:** Exposing `tokenizer_core::Tokenizer` directly to Python as a native extension via PyO3 and `maturin`.
    - *Pros:* Single source of truth with zero logic duplication and native Rust encoding throughput.
    - *Cons:* Requires compiling platform- and Python-version-specific `.pyd`/`.so` binaries and adds a Rust + `maturin` build dependency for anyone running inference.
  - **Status note:** `inference.py` still uses the pure Python tokenizer.

## 2026-12-12

- ✅ Done: **Bundled `dataclasses.asdict(model_config)` inside `checkpoints/best_model.pt`.**
  - **Reason:** Serializes architecture dimensions as a plain dictionary (avoiding custom class pickling) so `inference.py` can reconstruct `SLM(**checkpoint["config"])` without duplicating constants.
  - **Status note:** The path is now `models/best_model.pt`.

- ✅ Done: **Added GPU-synchronized training throughput logging (`tok_per_sec`) via `time.perf_counter()`.**
  - **Reason:** Calls `torch.cuda.synchronize()` before stopping/restarting the timer and resets `t0` *after* `estimate_loss` and `torch.save` finish so validation and disk I/O do not skew training tokens/sec when measuring the hardware efficiency factor for `sizer_core`.

## 2026-12-11

- ✅ Done: **Explicit GPT/LLaMA weight initialization (`std = 0.02`) in `model.py` (`_init_weights`).**
  - **Reason:** PyTorch's default `nn.Embedding` initializes weights with $\mathcal{N}(0, 1)$, which combined with weight tying (`lm_head.weight = token_embedding.weight`) inflated initial logit standard deviations to ~16 (`√256`) and spiked step-0 cross-entropy loss to `~222`. Initializing `nn.Linear` and `nn.Embedding` weights with $\mathcal{N}(0, 0.02)$ brought step-0 loss straight down to `~9.16`, matching the theoretical random-guess baseline of $\ln(9216) \approx 9.13$.

- 🔁 Superseded: **Training loop architecture (`train.py`): `AdamW` with decoupled weight decay, warmup + cosine LR decay, `bf16` autocast, and gradient accumulation.**
  - **Decoupled weight decay (`0.1` on 2D+ matrices, `0.0` on 1D `RMSNorm` scales):** Prevents weight decay from shrinking 1D normalization scale parameters toward zero while regularizing embedding and linear matrices; uses `fused=True` on CUDA.
  - **Gradient accumulation (`batch_size = 16`, `grad_accum_steps = 4` → `32,768` tokens/step across `2,400` steps):** Gives smooth ~32K-token gradient updates (~4 epochs over `19.35M` tokens) while keeping peak activation memory well within 6 GB VRAM on an RTX 3050, paired with `bf16` autocast and global gradient clipping at `1.0`.
  - **Linear warmup (`100` steps) + cosine decay (`6e-4` -> `6e-5`):** Stabilizes early `AdamW` variance estimates before smoothly decaying the learning rate over the ~4-epoch run.
  - **Status note:** v1 settings; see 2026-12-17 and 2026-12-25 for later values.

- ✅ Done: **Exact `bytes_per_token` calculation derived directly from the 5% validation split on disk (`compute_bytes_per_token`).**
  - **Reason:** Mirrors `tokenizer_core`'s lexicographical sort + `round(len * 0.95)` split and 16-byte `<|endoftext|>\n\n\n` per-paper suffix against `val.bin` token count (`size // 2`), avoiding hardcoded compression estimates and keeping validation bits-per-byte (`val_bpb`) comparable across future vocabulary experiments.
  - **Known limit:** Evaluates validation loss (`eval_iters = 20`) inside the loop at `step % eval_interval == 0` (`step == max_steps - 1` runs before the final optimizer step), and saves `checkpoints/best_model.pt` on best `val_loss` (ignored in `.gitignore`).
  - **Status note:** `train.py` now has a final post-loop evaluation, `eval_iters = 40` and saves to `models/best_model.pt`.

## 2026-12-08

- ✅ Done: **Built `model.py` on PyTorch `nn.Module` primitives rather than raw tensor/CUDA kernels.**
  - **Reason:** Hand-writing raw matmul, backward passes, and memory management from scratch cannot realistically match PyTorch's C++/CUDA-optimized kernels (such as cuBLAS and fused FlashAttention-2), which require low-level GPU programming I have not learned yet. Using `nn.Module`, `nn.Linear`, and `F.scaled_dot_product_attention` lets me hand-write and understand the Transformer architecture itself while relying on hardware-optimized kernels so training actually finishes on an RTX 3050.
  - **Status note:** The SwiGLU comparison mentioned under model architecture is still to be tested.

- ✅ Done: **Model architecture (`model.py`): RoPE, `RMSNorm`, fused QKV + SDPA, `GELU` MLP, and weight tying.**
  - **RoPE instead of learned positional embeddings:** Encodes relative distances directly in `Q`/`K` dot products without spending extra embedding parameters.
  - **`nn.RMSNorm` instead of `nn.LayerNorm` (Pre-Norm):** Drops mean-centering and bias parameters (modest ~2–5% speed gain at `d_model = 256` with simpler normalization).
  - **Fused `w_qkv` + `F.scaled_dot_product_attention(..., is_causal=True)`:** One `3 * d_model` matmul instead of three separate projections, and `is_causal=True` (with no explicit mask tensor) dispatches automatically to FlashAttention-2 on Ampere GPUs.
  - **Standard 4× `GELU` MLP over `SwiGLU` for v1:** Keeps the v1 feed-forward block simple (2 matrices instead of 3) before testing `SwiGLU` in later ablations.
  - **Weight tying (`lm_head.weight = token_embedding.weight`, `bias=False`):** Saves `2,359,296` parameters (`9,216 × 256`).

- 🔁 Superseded: **v1 model sizing (`vocab_size = 9216`, `d_model = 256`, `n_heads = 8`, `n_layers = 6`, `block_size = 512`, `batch_size = 16`, ~7.08M parameters).**
  - **Why ~10.9 tokens/param instead of strict 20 tokens/param:** Chinchilla's 20:1 ratio optimizes for compute-limited training on massive datasets, whereas this corpus is fixed at `19.35M` tokens. In a data-limited regime, multi-epoch training (up to ~4 epochs) with `Dropout(0.1)` and a wider `d_model = 256` avoids starving the Transformer blocks after the fixed `9,216`-token embedding table takes its share of parameters.
  - **Status note:** v2 uses 12 layers and a 768 context window (2026-12-25).

## 2026-12-06

- ✅ Done: **Batching reads the `.bin` files through `np.memmap` (`dataset_reader.py`).** Both files are opened read-only as little-endian `uint16` (`<u2`), matching how `write_tokens` stores them. A batch is `batch_size` random start offsets from `torch.randint(0, len(data) - block_size, ...)`; `x` is `data[i : i+block_size]` and `y` is the same window shifted by one token.
  - Reason: nothing is loaded into RAM up front, so the same code keeps working when the corpus grows from about 20M tokens to the planned 100M. Only the slices actually sampled get read.
  - The upper bound `len - block_size` keeps the last `y` slice inside the file (the last start gives a `y` window ending exactly at `len`).
  - Slices are cast to `int64` because the embedding layer needs integer (long) indices; `uint16` on its own would not work, and it is only safe because the vocabulary (9,216) is below 65,536.
  - Known costs, accepted for now:
    - Offsets are sampled with replacement, so there are no epoch boundaries. "4 epochs" in the sizer therefore means "4 x train-token-count tokens drawn", not four passes with every token seen exactly 4 times.
    - A window can start mid-paper or cross an `<|endoftext|>` into the next paper. The model sees one paper's end followed by the next paper's `[title]`; this is the same stream format the tokenizer encodes, but I have not measured whether it matters.
    - The loop over rows is plain Python (32 slices per batch). Fine at this size; revisit if data loading shows up when the training loop is profiled.
    - Validation batches are also random, so val loss is a noisy estimate; averaging over several batches (or a fixed set of offsets) will be needed in `train.py`.
  - Not verified: `__main__` only draws one batch and prints nothing, so shapes, dtype and the `y = x shifted by 1` property have not been checked. A test is planned (compare `y[:, :-1]` with `x[:, 1:]`, check shapes and dtype).

- ✅ Done: **Sizer token count now comes from `train.bin` (`dataset_tokens()` in `architecture.py`).** Value = file size / 2, train only, since val is never trained on. This replaces the characters / 3.5 estimate, which was off by about 5% and counted val papers too (decided 2026-11-28).

### Open items

- 🔧 Open: Add a batching test (shapes, dtype, `y` shifted by one) and make the `__main__` block use its own `block_size` / `batch_size` variables (it defines them but passes 64 and 32 directly).

## 2026-12-03

- ✅ Done: **BPE retrained strictly on the train split (95%) with `NET_MERGES = 8952`; determinism re-confirmed.** `create_dataset` now returns the train and validation text separately, and `bpe()` trains on the train split only so validation papers never leak into the learned merge table.
  - **Determinism verified:** Two fresh runs after deleting `merges.bin` produced byte-identical `merges.bin` files (verified via SHA-256: `D4B07CDA9899DED78BA692CA9B10796834FF0538ECDCE8558ECE561977192939`).
  - **Kept `NET_MERGES = 8952`:** Confirmed for this retrain so smaller vocabularies (such as 2,048 or 4,096) can still be tested later by truncating `merges.bin` without retraining.

- ⚠️ Partly done: **Automatic regeneration of `train.bin` and `val.bin` when `merges.bin` is retrained.** `main()` now tracks a `retrained` boolean flag; whenever `merges.bin` is missing and gets freshly trained, `train.bin` and `val.bin` are automatically overwritten instead of skipped.
  - **Reason:** Prevents the stale-file trap where deleting `merges.bin` left old `train.bin` / `val.bin` files on disk holding mismatched token IDs.
  - **Remaining limit:** Manually swapping in a pre-built `merges.bin` or modifying the corpus without deleting `merges.bin` still does not trigger re-encoding; `create_dataset()` also still reads the corpus at startup before checking whether any `.bin` files need to be generated.
  - **Status note:** A swapped `merges.bin` or a changed corpus still does not trigger re-encoding.

## 2026-12-01

- ✅ Done: **Reverted `arxiv.Client()` to default settings.** Dropped explicit `page_size=50, delay_seconds=5.0, num_retries=5` on `arxiv.Client()` so normal/moderate runs do not pay forced 5-second API paging delays.
  - Known cost, accepted for now: large queries (`max_results=5000`) may still hit arXiv rate limits; custom pacing can be restored if needed.

- 🔁 Superseded: **Expanded `SPLIT_COMMANDS` with additional split LaTeX commands.** Added common split arrows, relations, math alphabets, and accents, guarded by `(?![a-zA-Z])` so valid commands are not merged with following letters.
  - **Status note:** Replaced by `math_cleaner.py` (2026-12-18).

- ✅ Done: **Hardened `download_arxiv_text.py` (covers 2026-11-21 and 2026-11-29 downloader and math-cleaning items).**
  - Implemented newline/paragraph joining, split-command joining, glued-command spacing (`GLUED_STYLE_RE`), figure/TikZ/SVG filtering (`lx@`, `lxSVG`, `\pgf`), squished-text quarantine checks, and `\text{}` / `\mbox{}` / `\textit{}` / `\textbf{}` / `\textrm{}` whitespace/font cleanup directly in the downloader.
  - Fixed escaped-brace depth counting (`\{`, `\}`) in `strip_font_commands` (closes 2026-11-21 open item).
  - Fixed abstract/title LaTeX quote and inline font cleanup outside `$...$` in `normalize_metadata` (closes 2026-11-21 open item).
  - Fixed Python `< 3.12` f-string backslash `SyntaxError`, unclosed `$` on prose-like TeX annotations, and nested `ltx_Math` double-wrapping (`$$...$$`) in `clean_math_output`.
  - Fixed whitespace loss across inline HTML tags (`el.get_text(separator="").strip()` instead of `separator="", strip=True`), multi-paragraph `ltx_proof` block merging, `[cite]` vs. punctuation spacing order, and cross-quote regex matching.
  - Excluded non-prose nodes (`Comment`, `ProcessingInstruction`, `script`, `style`) and `ltx_displaymath` from prose node replacement, handled old-style arXiv IDs containing `/` when building filenames, retried transient HTTP `429`/5xx responses with backoff instead of skipping the paper, and wrapped `requests.Session()` in a context manager.

- 🔁 Superseded: **Lowercased math as well as prose and metadata (accepted trade-off).** Kept `.lower()` across prose, math, and metadata to save on tokenizer vocabulary and token counts, accepting the loss of case distinctions in math symbols and commands.
  - **Status note:** Casing is preserved since 2026-12-22.

- ✅ Done: **Rejected rewriting `download_arxiv_text.py` in Rust.** Runtime is dominated by network latency, rate limits, and polite pacing rather than CPU HTML/regex parsing, so a Rust rewrite would not meaningfully speed up downloads while slowing down iteration on cleanup heuristics.

## 2026-11-29 (session ran past midnight)

- ✅ Done: **Rule for the whole cleanup: count the affected files, readed real examples, then fixed, quarantined or accepted.** Reason: several first guesses were wrong until examples were read (for example `\dot sc` was in 7 files, not one paper, and `\nu llfont` turned out to be figure code, not a command). No fix was written from a guess.
  - Fixed only when the repair is exact and safe; quarantine when the damage cannot be repaired; accept when it is rare and cheap.
  - The same checks (file counts with `Select-String`) are re-run after every pass.

- ✅ Done: **Windows line endings fixed.** Cause (likely, not confirmed): Python's text-mode write turned `\n` into `\r\n`; the decoded tail of `val.bin` showed `\r\n`. Fix: `newline="\n"` in the downloader's `open`, and the existing files converted. 
  -Verified: files containing `\r` = 0.

- ✅ Done: **LaTeX quotes in abstracts fixed in prose only.** Abstracts come from the arXiv API (raw author text), bodies from ar5iv (already curly quotes, mapped to `"`), so the same quote had two spellings in the corpus.
  - `normalize_metadata` splits the text on `$...$` regions and rewrites the two-backtick and two-apostrophe forms only outside math, so a derivative like `f''(x)` is safe.
  - Verified: 12 files still contain the double-backtick, all inside math on line 46 or later, none in an abstract.
  - Not handled: the single-backtick forms (a lone apostrophe is also a contraction).

- ✅ Done: **Mid-sentence newlines in the body replaced by spaces.** The LaTeX source's own line wrapping survived into the text nodes, so a block had a newline every 60-70 characters; the model would have learned to break lines at arbitrary points and the tokenizer spent tokens on `\n`. Blocks are already separated by `\n\n`, so a single newline inside a block carries no meaning.
  - `[title]` and `[abstract]` stay on lines 1-2. Verified: every file has exactly two single newlines.
  - Accepted loss: `clean_paper_text` already glued `word-\nword` into `wordword`, so "well-known" may be stored as "wellknown". Not recoverable, and rare.

- ✅ Done: **Split LaTeX commands fixed with an explicit table of 14 pairs, never a pattern.** The converter's math arrives with commands cut in two (`\right arrow`, `\subset eq`, `\text style`, 303 files at the first count). Joined: `\textstyle`, `\textup`, `\textnormal`, `\textsc`, `\textrm`, `\textbf`, `\subseteq`, `\rightarrow`, `\dotsc`, `\bigcup`, `\bigcap`, `\limsup`, `\liminf`, `\leqslant`. A pair is joined only when the next character is not a letter.
  - Left alone on purpose: a command followed by a separate variable or word, such as `\int dx`, `\cdot tanh`, `\Delta LP`, `\lambda MI`. Joining these would create commands that do not exist.
  - Verified: split-pair count = 0.

- ✅ Done: **Figure code that leaked in as "math": 13 files quarantined.** Markers `lx@`, `lxSVG`, `\pgf` (TikZ/SVG internals) can never be real math.
  - Kept on purpose: `2101.09957`, `2104.02746`, `2605.08529`. They contain `\hboxto` but it is ordinary typesetting (composite relation symbols, negation slashes).
  - `@{` was not used as a marker: it is a legitimate column spec in arrays.

- ✅ Done: **Squished text: quarantine, not repair.** Spaces were lost (`userpromptis`) and cannot be recovered from the stored text. Guessing word boundaries was rejected as unreliable.
  - 46 files from the first pass (14 squished prose, 32 squished `\text{}`), then 7 more after measuring: `1904.05526`, `2603.11117`, `2608.11479`, `1904.09408`, `2104.13478`, `1906.07405`, `2012.01935`.
  - Dropped idea: delete only the damaged math instead of the file. It works for display blocks (`[eq]` lines) but most damage is inline inside prose, where deleting leaves broken sentences (`1904.05526` also has unclosed braces and 0 `[eq]` lines). `2603.11117` was the only file with all damage in `[eq]` lines; still quarantined, because one file does not justify a new pass that has to be verified.
  - Quarantine is reversible, and the files can be re-fetched cleanly after the downloader is fixed. The Rust code reads only `dataset/arxiv_texts`, so quarantined files cannot leak into training.
  - Result: 844 active, 66 quarantined, 910 originals in `dataset/arxiv_texts_backup`.

- ⚠️ Partly done: **Accepted leftovers (they cost a few odd tokens; not worth more passes).**
  - Glued style commands such as `\displaystyleW` and `\scriptscriptstyleoriginal` (certain damage, easy dictionary fix, count not yet measured).
  - Lost control spaces (`compute\the\gradient`), unrecoverable.
  - Bare `\dot s` / `\cdot s` standing for `\dots` / `\cdots`: ambiguous, needs context rules, skipped.
  - Cosmetic spacing such as `( 1)` and `honest-but- curious`.
  - The remaining squished `\text{}` blocks (383 before the last 7 files left), thinly spread.
  - **Status note:** Glued style commands are now handled by `math_cleaner.py` (2026-12-18); other leftovers stay accepted.

- ✅ Done: **BPE will train on the train split only (decided).** Currently `read_files` reads every paper in directory order while `create_dataset` sorts the names and holds out the last 5%, so the tokenizer has seen the validation papers and bytes per token is optimistic.
  - *(Covered 2026-12-03: implemented in `create_dataset` / `main()`, retrained, and test results updated.)*

- ✅ Done: **Keep `NET_MERGES = 8952` for the retrain (proposed, not confirmed).** A `merges.bin` stays valid when truncated, so 2,048 and 4,096 vocabularies can be tested later by loading the first N merges, with no BPE retraining. Compare runs by bits per byte (loss in nats / ln 2 / bytes per token); loss per token is not comparable across vocabularies, and a smaller vocabulary raises the token count without adding information.
  - *(Confirmed 2026-12-03: kept at 8,952 merges for the train-only retrain.)*
  - **Status note:** Confirmed on 2026-12-03.

- ✅ Done: **Downloader must be fixed before any further download (decided, and implemented).** Missing in `download_arxiv_text.py`: newline joining, the split-command table, glued-command spacing, figure-code rejection, squished-text detection, `\text{}` whitespace handling. Repaired what is exact; rejected (or saved straight to quarantine) what cannot be repaired. Plan to put the cleanup in one shared function so the downloader and any one-off pass use one definition of "clean", and keep the script that did today's one-off fixes in the repo.
  - *(Covered 2026-12-01: newline joining, `SPLIT_COMMANDS`, `GLUED_STYLE_RE`, figure-code rejection, squished-text quarantine, and `\text{}` handling are now implemented in `download_arxiv_text.py`.)*

- ⚠️ Partly done: **arXiv API returned HTTP 429 at result 900 (page 10 of the search).** Rerunning re-walks all earlier pages, so every run costs more requests as the corpus grows. Wait before rerunning. Ideas parked: date-window searches, handling the failure around the search iteration (it sits outside the per-paper `try`), and fetching ar5iv pages directly from known IDs.
  - **Status note:** Transient 429 errors are now retried (2026-12-01); date-window search and direct ID fetching remain parked.

### Open items

- 🔧 Open: Print one raw `application/x-tex` annotation (for a formula that came out as `\dot sc`) before any of our functions run. If the stray space is already there, the converter causes it and the table is the only fix; if not, one of our functions inserts it.
  - **Status note:** Result of this check is not recorded.

- ✅ Done: Count files with a letter glued after `\displaystyle`, `\quad`, `\qquad`, `\scriptstyle` or `\scriptscriptstyle`, and decide whether the dictionary fix is worth it.
  - **Status note:** Handled by the glued-macro splitting in `math_cleaner.py` (2026-12-18).

- 🔧 Open: The "4 epochs" rule in `sizer_core` is a rule of thumb (little loss up to about 4, diminishing after), not a law; treat it as tunable.
  - **Status note:** Ongoing: v2 ran about 6 epochs.

## 2026-11-28

- ⚠️ Partly done: **Tokenizer tests moved into `tokenizer_core/src/tests.rs` and run with `cargo test --release -- --nocapture`; `docs/tokenizer_tests_results.md` now holds results only.** Reason: the results file held a second copy of `main()` and `verify_incremental_bpe` that was already out of date (hardcoded 264 and tag table), and two copies of code drift apart.
  - Three tests pass: round trip and special-token counts (`test_tokenizer_effectiveness_and_tags`), `train.bin` / `val.bin` format (`test_train_and_val_bins`), and the incremental recount (`verify_incremental_bpe`).
  - Limits, known and accepted for now: the tests read `merges.bin`, `train.bin` and `val.bin`, so `cargo run --release` must run first; the first test trains and writes `merges.bin` if it is missing and tests run in parallel, so a clean checkout can race; only the head of `train.bin` and the tail of `val.bin` are decoded; the recount still tests a copy of the merge loop, not `bpe()`.
  - **Status note:** The listed test limits remain.

- ✅ Done: **Use the real token count, not the characters / 3.5 estimate.** The first encoded corpus gave 12,445,104 train and 997,753 val tokens; the real ratio was about 3.3 characters per token, so the estimate was roughly 5% low. The sizer should take the count from the size of `train.bin` divided by 2 (train only, since val is not trained on). *(Counts changed on 2026-11-29, see below. `data_extractor.py` can be removed once `architecture.py` reads the file size.)*

## 2026-11-26

- ✅ Done: **Hardware detection (`architecture.py`) hardened against Windows iGPU/ROCm conflicts and missing PyTorch.**
  - **Integrated GPU filtering (`< 1024` MiB VRAM) & subprocess timeouts:** On Windows laptops with both an AMD integrated GPU and a discrete NVIDIA GPU (such as the RTX 3050 test laptop), `scan_hardware()` was probing both `nvidia-smi` and AMD ROCm CLI tools (`amd-smi` / `rocm-smi`), causing Windows console/system errors (`diskpart`-style popups and stalled probes) and treating the AMD iGPU as a selectable discrete GPU. Fixed by suppressing Windows subprocess console windows (`CREATE_NO_WINDOW`), enforcing a 10-second timeout on all vendor CLI calls, and ignoring any AMD device reporting under 1024 MiB of VRAM.
  - **Lazy `torch` import & clean exit on missing binary:** Moved `import torch` inside the GPU-only branch with an explicit `ImportError` message so hardware scanning runs even before PyTorch is installed, and added a `q` quit option when the `sizer_core` release binary is missing instead of looping indefinitely.

- ✅ Done: **Committed `.vscode/settings.json` for `.venv` auto-activation.** Added workspace settings (`python.defaultInterpreterPath` and `python.terminal.activateEnvironment`) to the repository so VS Code and Cursor automatically activate `.venv` in new integrated terminals once created, reducing friction and preventing accidental global PyTorch installs.

- ⚠️ Partly done: **Parallelized chunk encoding with `rayon` in `tokenizer_core` (BPE training still single-threaded).** Added the `rayon` crate so `encode` processes split text chunks in parallel across CPU cores (`par_iter`), speeding up inference and corpus encoding.
  - **Why only `encode` for now:** Each chunk in `encode` is completely independent and replays a fixed, read-only merge lookup table, making data parallelism trivial and deterministic.
  - **Planned next:** Apply `rayon` to the BPE training loop (`bpe()`), where chunks are already stored as independent `(chunk, count)` entries and local pair-count deltas can be computed in parallel before merging counts deterministically.
  - **Status note:** `encode` is parallel; `rayon` in `bpe()` is not recorded as done.

## 2026-11-21

- ✅ Done: **Dropped `download_english_data` and `english_dataset`; ingestion is arXiv-only.** Reason: aligns the setup with the domain-specific arXiv corpus rather than off-topic fiction.

- ⚠️ Partly done: **Structural tags added as special tokens; merges now start at 264.** The downloader writes `[title]`, `[abstract]`, `[body]`, `[eq]` (display equations), `[proof]` and `[section]` (top-level section titles) in the text, and `[cite]` and `<|endoftext|>` as before. Each is one fixed token: `[cite]` 256, `<|endoftext|>` 257, `[title]` 258, `[abstract]` 259, `[body]` 260, `[section]` 261, `[eq]` 262, `[proof]` 263.
  - Reason : the model sees document structure as single, unmergeable tokens, so it can learn where equations, proofs and sections start. The tags are matched first in the regex, like `[cite]`, so merges cannot split them or glue them to neighbours.Some of these also help later on in infrencing.
  - The `arxiv id--` line was dropped; title and abstract stay, lowercased and whitespace-normalized, with the tags as markers. Sub-section titles are not tagged, and a proof block is flattened into one block (no `[eq]` inside it).
  - Because the downloader skips existing files, the whole corpus had to be re-downloaded in the new format and the tokenizer retrained. Done.
  - Known risk, accepted for now: the tag list is written separately in `split_text` (two regexes), `bpe`, `build_vocab`, `encode`, the tests and the toy corpus, plus a hardcoded 264 and some stale comments. A missed place gives silent mismatches (for example training that splits a tag into bytes while encoding maps it to one ID). Planned fix: one shared table with text and ID together, from which the regexes, the lookup and the first free ID are derived.
  - A second consequence: an old `merges.bin` (trained before the tags) would load without error and overwrite the tag entries in `build_vocab`. Planned guard in `loader`: first merged ID equals the first free ID (256 + number of specials), IDs are consecutive, both children are smaller than the new ID, and the merge count is the expected one. Not implemented yet.
  - **Status note:** Loader guard added and `SPECIAL_TOKENS` is the single ID list; the regexes and `tests.rs` still mirror it by hand.

- ✅ Done: **Vocabulary reduced to 9,216 (`NET_MERGES` = 8,952).** 256 bytes + 8 special tokens + 8,952 merges = 9,216 (a multiple of 64).
  - Reason: on the first corpus the 16,384-token run ended with a last-merge frequency of 10 (25 on the second corpus), and the embedding table (vocabulary x model width) would take most of a roughly 2.5M-parameter budget. For illustration: 16,384 x 128 is about 2.1M.
  - Current run: winning-pair frequency was 8,372 at merge 500, 3,386 at 1,000, 1,273 at 2,000, 409 at 4,000, 106 at 8,000 and 84 at the last merge (iteration 8,951). About 84 x 4 epochs is roughly 330 sightings for the rarest tokens, a reasonable level.
  - Still open: 9,216 x 128 is about 1.2M (nearly half of the budget), 9,216 x 64 about 0.6M. Revisit once the model width is chosen.
  - Because training is deterministic and each merge depends only on earlier ones, the first N records of `merges.bin` are exactly what an N-merge run would produce, so smaller vocabularies can be compared by loading only the first N merges (the ID space then ends at 263 + N). Smaller vocabularies compress less, so the token count changes with the choice and must be re-measured.
  - **Status note:** Model width chosen (`d_model = 256`, 2026-12-08).

- ⚠️ Partly done: **Tokenizer tests; results in `docs/tokenizer_tests_results.md`, now one unified block labeled with `NET_MERGES`.** Checked: lossless round trip on a sample with all specials, on edge cases (adjacent and malformed tags, empty and whitespace-only strings, nested-brace math, Unicode) and on 10 papers; special-token counts per string and per paper; ID range; and the incremental recount below. Result on 10 papers: 489,897 bytes into 139,784 tokens, 3.50 bytes per token.
  - Limits: a unit-test round trip alone passes even with suboptimal merges *(subsequently, end-to-end training + `inference.py` generation on 2026-12-17 confirmed `merges.bin` is functionally valid and consistent between Rust and Python, though compression optimality and rare tail merges remain untested)*.
  - Hygiene rule: every result block must say which `merges.bin` (here, `NET_MERGES`) it came from. Earlier the file mixed results from two different `merges.bin` files.
  - **Status note:** Tests pass; compression efficiency and rare tail merges are still untested.

- ⚠️ Partly done: **Incremental pair counts verified against a full recount.** A test (`verify_incremental_bpe`) runs the incremental update and a naive recount side by side on a toy corpus and compares the winning pair and its count at every step; it passed across 40 merges.
  - Limits: it tests a copy of the merge loop, not `bpe()` itself; it shares `apply_merge` and `count_pairs` with the real path; it compares only the winner (a wrong subtraction for an absent pair is silently ignored by `adjust_pairs`); and the toy corpus has no long chunks or multi-byte text. Planned: call the same merge-step function from both, compare the full maps every few steps, count the steps actually run, and run it once on a real paper sample.
  - **Status note:** The check passes, but it tests a copy of the merge loop, not `bpe()`.

- ✅ Done: **Determinism check: two fresh training runs gave byte-identical `merges.bin`.** Compared with `fc /b` after deleting the old file before each run, on the earlier corpus and tokenizer version. Rust's `HashMap` order is randomized per run, so this shows the explicit tie rule and sum-based counts remove any dependence on visiting order. I
  - Determinism alone does not show that the merges are optimal *(functional correctness was later confirmed via end-to-end training + `inference.py` generation on 2026-12-17; compression efficiency against a reference tokenizer remains open)*.

- 🔁 Superseded: **Token count estimate: characters / 3.5, as an integer.** `data_extractor.py` estimates 12,714,236 tokens (about 44.5M characters), so the data limit (tokens x 4 / 20) is about 2.5M parameters. Data is the binding constraint: every other limit is far higher.
  - 3.5 comes from the 10-paper check above. It is a bytes per token figure, while the extractor counts characters without newlines; the text is mostly ASCII, so the difference is probably small. Counting file bytes would match the units. The ratio must be recomputed whenever the vocabulary or data changes.
  - Bug fixed earlier the same day: dividing with `//` by a float gives a float (`12286188.0`), and the Rust sizer parses the token count as an integer and would exit with an error. The value is now converted with `int(...)`.
  - **Status note:** Replaced by the exact count from `train.bin` (2026-12-06).

- ⚠️ Partly done: **Plan the data collection from the target size.** Working backwards from the sizer's rule (tokens = 5 x parameters): about 100M tokens (roughly 350 MB of text) supports about 20M parameters, so the corpus is about 8 times too small for that. A 24-hour run at the current benchmark and the 0.3 placeholder factor supports roughly 44M parameters (hand calculation), so data beyond that has no use yet.
  - Order: scale up the existing arXiv pipeline first (it already handles math, citations and cleaning); run a batch of a few hundred papers to measure average cleaned size and failure rate; only add a second source type (textbooks, lecture notes) if arXiv runs short, and keep off-topic text small. Open: the licensing question (see 2026-10-25) must be answered before a bulk download.
  - **Status note:** Corpus reached about 47.4M tokens of the 100M planned. The 5 tokens per parameter rule here differs from the current 20.

- ✅ Done: **Downloader reruns are cheap and "N" means new papers (implemented).** The search is iterated lazily (no `list(...)`), the user's number is "N new papers" (only successful saves count; skipped and failed papers do not), and the search `max_results` is a separate safety cap of 5,000. The `stat.ML` term now has its `cat:` prefix. The minimum cleaned length was raised from 100 to 500 characters.
  - Known remaining costs: each run still walks past existing papers from the top of the results (about one page of 100 per 100 existing papers); the 500-character minimum will not catch partial conversions like the Adam paper (1412.6980); there is no end-of-run summary and no stop after repeated network errors.

- ⚠️ Partly done: **Math cleaning: three review findings fixed, a few left open.**
  - Fixed: `\beta` is no longer in the font-command list (it is a real symbol); `strip_font_commands` removes the command, its opening brace and only the matching closing brace by counting braces, so nested braces stay balanced, and an unclosed command no longer loops forever; `clean_math_whitespaces` keeps one space after a backslash-command followed by a letter, so `\sum i` does not become `\sumi`.
  - Still open: `\text{...}` and `\operatorname{...}` lose their spaces, escaped braces `\{` `\}` are counted as real braces, the abstract and title are lowercased with raw LaTeX left uncleaned (lowercasing turns `\Delta` into `\delta`), and these functions have no tests of their own (suggested inputs: `\mathbf{W_{1}}`, `\mathrm{d}^{2}`, `\mathbf{\mathrm{x}}`, `\beta{x}`, `\sum i`, an unclosed `\mathbf{W`, with balanced braces checked).
  - *(Covered 2026-12-01: `\text{...}` whitespace handling, escaped braces `\{` `\}` in `strip_font_commands`, and abstract/title inline LaTeX cleanup in `normalize_metadata` are now implemented in `download_arxiv_text.py`; math intentionally remains lowercased for tokenization efficiency.)*
  - *(Subsequently updated on 2026-12-21 to preserve original casing.)*
  - **Status note:** Later fixes on 2026-12-01 and 2026-12-18; dedicated tests for the math functions are not recorded.

## 2026-11-19

- ✅ Done: **Encoding replays merges in the order they were learned: lowest merged ID first.** For each chunk, `encode` looks at all adjacent pairs, picks the one whose merge has the smallest new token ID (learned earliest), applies it everywhere in the chunk, and repeats until no learned pair is left.
  - Reason: during training the most frequent pair was merged first, then the next, so the tokens of any word were formed in ID order. Replaying in the same order reproduces the segmentation training would have produced. Applying merges in any other order (for example left to right) could give a different, worse split of the same word.
  - The same `split_text` function is used by training and by `encode`, so both cut the text into identical chunks. Merges never cross a chunk boundary in either.
  - Special tokens skip the merge step and map straight to their IDs.
  - Text never seen in training still encodes: whatever cannot be merged stays as raw bytes (IDs 0-255). This is the main reason for working on bytes instead of characters; there is no unknown token.
  - Known costs, accepted for now:
    - The merge lookup table must be built once and reused before encoding a whole corpus.
    - Each round scans every pair in the chunk and rewrites the chunk, so the cost per chunk grows quickly with its length. Chunks are single words or whitespace runs, so they are short, but a very long unbroken string would be slow.
    - *(Verified 2026-12-17: end-to-end training on Rust-encoded `train.bin` followed by Python `BPETokenizer` decoding in `inference.py` produced coherent English, LaTeX, and `[cite]` tags, confirming matching merge replay and valid byte reconstruction.)*

- ✅ Done: **Decoding concatenates the bytes of each token and converts to a string with `from_utf8_lossy`; an unknown ID returns an error.**
  - Reason: every token is a byte sequence, so decoding is just a lookup and a join. An unknown ID means a bug or a corrupt stream, so it is reported instead of skipped silently.
  - Caveat: `from_utf8_lossy` replaces invalid UTF-8 with a replacement character instead of failing. For a full encode-decode round trip this never happens, but a token boundary can fall in the middle of a multi-byte character, so decoding a partial sequence (for example text generated one token at a time) can show replacement characters temporarily.

- ✅ Done: **A round-trip check runs at the start of the tokenizer's `main()`:** one sample sentence is encoded, decoded, and compared with the original using `assert_eq!`. It is a cheap guard against a broken `build_vocab`, `encode` or `decode`, and proves that special tokens survive. It is one sentence, not a test suite (larger tests: see 2026-11-21).

## 2026-11-15

- ✅ Done: **Each distinct chunk is stored once, with a count.** The text is split into chunks, and the same chunk (for example the word "the" or a single space) repeats thousands of times. A `HashMap<Vec<u16>, usize>` counts every distinct chunk while reading, then it is turned into a `Vec<(chunk, count)>` that the merge loop can edit.
  - Reason: merging a word once and multiplying by its count gives exactly the same pair counts as merging every copy, with far less work and memory.
  - The order of the `Vec` is arbitrary (it comes out of a `HashMap`). That is fine because pair counts are sums and the tie rule is explicit, so the learned merges do not depend on the order.

- ✅ Done: **Pair counts are computed once and updated incrementally, not recounted every iteration.** The old loop recounted every pair in every chunk for each merge, which cost (corpus size x number of merges). Now, after each merge:
  - the winning pair's entry is removed from the counts;
  - only the chunks that contain the winning pair are touched: their old pairs are subtracted (times the chunk count), the chunk is rewritten, and its new pairs are added (times the chunk count).
  - Risk: a mistake in this bookkeeping would silently give wrong counts and therefore different merges. *(Checked against a full recount on 2026-11-21, see below.)*
  - Side effect: `swap_remove` reorders the `IndexMap`, which is harmless now that the tie rule is explicit.

- 🔁 Superseded: **Vocabulary size set to 16,384 tokens (`NET_MERGES` = 16,126).** 256 bytes + 2 special tokens + 16,126 merges = 16,384 (2^14), chosen as a power of two for GPU alignment.
  - Caveat (added 2026-11-19): the real requirement for tensor-core efficiency is usually that dimensions are multiples of 8 (or 64 for the best kernels), not that they are powers of two. I should not claim that a power of two is required, and I have not measured any speed difference.
  - *(Superseded 2026-11-21: the vocabulary is now 9,216, see below.)*
  - **Status note:** Vocabulary is 9,216 (2026-11-21).

- ✅ Done: **PDF input removed.** `data_extractor.py` no longer reads PDFs; `pymupdf` and `dataset/pdfs/` are gone from the setup.
  - Reason: arXiv text now comes from the ar5iv HTML download (see 2026-10-25), which keeps math as LaTeX and identifies citations, tables and authors by class, so the PDF path was no longer needed.

## 2026-11-13

- ✅ Done: **Explicit BPE tie-breaking rule: smallest `(left, right)` token ID pair wins.** Replaced implicit `max_by_key` insertion-order tie resolution with an explicit `max_by` comparison: compare frequency first, and on a tie pick the lexicographically smallest `(left, right)` token ID tuple (`b.0.cmp(a.0)`).
  - Reason: relying on `IndexMap` insertion order means changing file read order or switching to an incremental pair-counter later could silently change which merges get learned. Comparing token IDs directly guarantees identical merges regardless of traversal order.

- ✅ Done: **Vocabulary (`HashMap<u16, Vec<u8>>`) is rebuilt in RAM from `merges.bin`, not stored in a separate file.** `loader` reads the 6-byte records from `merges.bin`, and `build_vocab` reconstructs the byte sequences for the raw bytes, the special tokens and every merged ID in creation order.
  - Reason: `merges.bin` already encodes the full merge tree. Rebuilding the lookup table at startup takes under a millisecond and avoids keeping two files in sync or inventing a variable-length binary format for multi-byte tokens.

- ✅ Done: **TFLOPS benchmark (`architecture.py`) hardened for laptops and multi-GPU systems.**
  - **12-second thermal soak + median reporting:** Replaced the 10-iteration warmup with a 12-second continuous matmul loop so laptop GPUs settle past short-term boost clocks into sustained TDP, and switched from mean to median TFLOPS to ignore background OS spikes.
  - **Native BF16 only (`including_emulation=False`):** Checks `torch.cuda.is_bf16_supported(including_emulation=False)` on PyTorch 2.4+ (falling back to compute capability `>= 8.0` on older versions) so pre-Ampere GPUs use native FP32 instead of slow software-emulated BF16.
  - **Vendor-to-PyTorch GPU index verification:** Sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` before importing PyTorch and matches the vendor tool's reported GPU name against `torch.cuda.get_device_name()` (`resolve_pytorch_index`) so iGPU + dGPU or multi-GPU machines benchmark the selected card.

## 2026-11-09

- ⚠️ Partly done: **Learned merges are stored in a binary file (`merges.bin`), not JSON.**
  - Format: one fixed 6-byte record per merge: left token, right token, new token ID, each a little-endian `u16`. Records are in the order the merges were learned, because encoding has to replay them in that order.
  - Why binary:
    - Every field is a `u16`, so a record is exactly 6 bytes. Reading is `from_le_bytes` on 6-byte slices; there is no text parsing, no quoting and no number-to-text conversion in either direction.
    - It is compact: 6 bytes per merge, against 20 or more as JSON text. A full vocabulary of about 65k merges is roughly 390 KB.
    - The file is the data, with no formatting choices (spacing, key order, number style) that could differ between runs or tools.
  - Why not JSON: it costs a parser, and numbers become text and back again. Its one real advantage is that I can open it and read it.
  - Honest caveats:
    - The speed gain is real but small. At 200 merges (1.2 KB) loading is instant either way; it only starts to matter near the full vocabulary. I picked binary mainly for simplicity of reading and writing fixed-size records, not because the current file is slow.
    - Binary is not "the industry standard" for tokenizers. GPT-2 uses a JSON vocabulary plus a plain-text merges file, tiktoken uses text files, and Hugging Face tokenizers use JSON. Binary is a legitimate choice, but I should not justify it by saying everyone does it.
    - Costs I accept: the file cannot be read by eye (a small debug print or dump tool will be needed), and it has no header or version number. If the format changes (for example a vocabulary above 65,535, which would need `u32`, or a change to the special-token list), old files would be misread silently. Possible fix later: a few header bytes with a format version and the merge count. *(This cost became real on 2026-11-21, see below.)*
  - Check to add: file size must be a multiple of 6 and equal 6 x the number of merges.
  - **Status note:** The loader checks size and ID order (see README). A file header and an expected merge count are not recorded.

- ✅ Done: **`merges.bin` is not committed.** Added to `.gitignore`. It is generated output that can be rebuilt from the dataset, and the dataset itself is not in the repository.

- ✅ Done: **End-of-document token `<|endoftext|>` = ID 257.** `read_files` appends it after every paper. *(Merged tokens originally started at 258; they now start at 264, see 2026-11-21.)*
  - Reason: without a separator the end of one paper runs straight into the start of the next, and the model would learn that unrelated text follows each other. At inference it also gives the model a way to say "this document is finished".
  - It is matched first in the regex and kept as one chunk, like `[cite]`, so merges can never split it or glue it to a neighbour.
  - Special tokens take the fixed IDs just above the raw bytes, before any learned merge, so their IDs never change when the number of merges changes.

- 🔁 Superseded: **Math text: strip LaTeX font commands and whitespace inside `$...$`.** `\mathrm`, `\mathbf`, `\it`, `\bf` and similar only change how a formula looks, not what it means, and each variant gives the tokenizer a different spelling of the same thing. Spaces inside math are removed for the same reason. *(Review on 2026-11-21 found three problems, fixed the same day, see below.)*
  - **Status note:** Math cleanup now lives in `math_cleaner.py` (2026-12-18).

## 2026-11-05

- ✅ Done: **Replaced HashMap with IndexMap.** I chose `indexmap` over `HashMap` and accepted the extra dependency.
  - A `HashMap` cannot look up items by numeric position without a slow manual search; `IndexMap` can do it quickly.
  - `HashMap` iterates in a scrambled, random order (a defence against HashDoS attacks). I do not need that defence, and the random order is a real drawback for BPE: when two pairs have the same count, the winner would change from run to run. With `IndexMap` the order is the insertion order, so two runs on the same data give the same merges.
  - Update 2026-11-15: the tie rule is now explicit (see below), so determinism no longer depends on the map's order. `IndexMap` is kept for now; revisit whether the dependency is still worth it.
  - Update 2026-11-26: Kept `IndexMap`. Even though tie-breaking no longer relies on insertion order, `IndexMap` + `swap_remove` stores entries in a dense, contiguous `Vec`, making the 8,952 full-map `max_by` scans significantly more cache-friendly and faster than iterating over a sparse `HashMap`.

## 2026-10-25

- ✅ Done: **arXiv source: PDFs -> ar5iv HTML.** `download_arxiv_data.py` (PDF download) replaced by `download_arxiv_text.py`. Reason: HTML exposes math as LaTeX in an annotation element, and citations, tables and authors can be identified by class.

- ⚠️ Partly done: **Tables: drop by content, not by class name.** Dropping every `ltx_tabular` also deleted multi-line display equations in some papers (1901.06610: 8 of 12 equation rows sat inside a tabular). Rule now: keep a table only if it contains an equation row (`eqn_row` class). Tested on 2 papers so far (1901.06610, 2103.07492); needs more.
  - **Status note:** Tested on 2 papers; wider testing is not recorded.

- ✅ Done: **`ltx_tag`: keep section numbers, drop equation labels.** `ltx_tag` is used for section numbers, equation labels, captions, footnotes and bibliography items. Rule: drop a tag only if its parent's class contains `eqno`. Reason: the model should not learn to emit `(6)` after every formula.

- 🔧 Open: **Equation mentions ("Eq. 2") left as they are for now.** Labels are gone, so mentions point at nothing. Options considered: leave, placeholder token (like `[CITE]`), strip. Parked until there are many papers to count real spellings.
  - **Status note:** Parked until mention spellings are counted.

- ✅ Done: **Hardware speed: own benchmark only.** An unsourced claim of 35-45 TFLOPS for the RTX 4050 was rejected; spec-sheet fp32 is about 9 TFLOPS (Notebookcheck), real value comes from the matmul benchmark on that laptop.

- 🔁 Superseded: **Fiction (BookCorpus): at most ~10% of the mix, or none.** About 10M of the 11.1M tokens counted so far; not on topic. Final mix to be decided with small experiments. *(Superseded 2026-11-21: the English data was dropped entirely.)*
  - **Status note:** English data dropped on 2026-11-21.

- ⚠️ Partly done: **Licensing: filter before any bulk download.** Excluded: arXiv's perpetual non-exclusive license. Usable: CC0, CC BY. Careful: BY-SA / NC variants. Skipped in v1: NC-ND.
  - **Status note:** The README still lists paper licensing as unsettled.
