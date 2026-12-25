# SLM Creation

A from-scratch, locally-trainable, hyperspecialized small language model (SLM) trainer.

This project trains a small text-only language model **from scratch** (random weight initialization, no fine-tuning of existing pretrained models) in PyTorch. The model is sized to fit what the user's own hardware can realistically train, capped at 100M parameters.

The v1 target is a model hyperspecialized in **neural networks**, built for my own use.

## About this project

This is an open-ended personal learning project (roughly a 5–6 month effort, with no fixed deadline). All core systems, ML components, and data pipelines (`sizer_core`, `tokenizer_core`, `architecture.py`, `dataset_reader.py`, `model.py`, `train.py`, `inference.py`, and the core `download_arxiv_text.py` / `math_cleaner.py` architecture) are handwritten by me, with heavy AI assistance used specifically for edge-case HTML/LaTeX regexes, Unicode normalization tables, and `pylatexenc` macro rules. Design decisions and dropped ideas are logged in [docs/decisions.md](docs/decisions.md), tokenizer tests in [docs/tokenizer_tests_results.md](docs/tokenizer_tests_results.md), troubleshooting notes in [docs/troubleshooting.md](docs/troubleshooting.md), the v1 GPU run report in [docs/training_report_v1.md](docs/training_report_v1.md), and qualitative v1 generation samples in [docs/samples.md](docs/samples.md).

I do not own a GPU for my primary development environment. Real training and benchmarking run locally on a laptop with an NVIDIA RTX 3050 (6 GB VRAM). Single-GPU NVIDIA code paths are verified, while multi-GPU selection and AMD GPU paths (`amd-smi`, `rocm-smi`) rely on community hardware testing.

## Planned pipeline

1. **Hardware detection**: NVIDIA, modern or legacy AMD, or CPU-only fallback.
2. **Sizing**: `sizer_core` (Rust) computes a feasible parameter count as the smallest of four limits:
   - **Memory**: parameters that fit in VRAM (about 20 bytes each: fp32 weights, gradients, two Adam states, a little for autocast copies; 10% cushion; activations not included).
   - **Time**: Chinchilla rule (tokens = 20 x parameters), 6 FLOPs per parameter per token, and an efficiency factor on the measured bf16 matmul speed. Parameters scale with the square root of FLOPs, so a 2x error in the factor changes the result by only about 1.4x.
   - **Data**: tokens x 4 epochs / 20.
   - **Cap**: 100M.
3. **Specialization matching**: an LLM matches the user's topic to a pre-curated dataset (skipped for v1; the target is fixed).
4. **Data ingestion**: Python collection and cleaning, then a Rust pipeline (`tokenizer_core`): the tokenizer trains BPE on the train split, and the ingestion step encodes the corpus into `train.bin` / `val.bin`. Batching into training is done in Python by memory-mapping those files.
5. **Training**: plain backpropagation in bf16 mixed precision (fp32 master weights and optimizer state).
6. **Output**: a small local model, with KV-cache planned for inference.

## Current status

- ✅ **Hardware detection** (`architecture.py`): detects the GPU (name, VRAM in MiB, index), lets the user pick one if several exist, and asks for the training-time budget in whole hours. Tested on an RTX 3050 laptop GPU; AMD paths are open for community testing. On a CPU-only machine the script currently stops after printing a notice: benchmarking and sizing are skipped, so there is no CPU sizing path yet. Devices reporting under 1024 MiB of VRAM are ignored to filter out integrated graphics, and vendor CLI queries enforce a 10-second timeout. The interactive flow is guarded behind `if __name__ == "__main__":`, and `torch` is only imported once a GPU is detected.

- ✅ **TFLOPS benchmark** (`architecture.py`): 4096x4096 matmul on the selected GPU, in bf16 when natively supported (otherwise fp32, and it says so), after a 12-second thermal warmup. Reports the median of 10 runs. Matches the vendor tool's GPU name to PyTorch's device so the right card is benchmarked. Measured on the RTX 3050 laptop GPU (6 GB, Windows 11): native bf16 median is around **~16.6 TFLOPS** plugged in (65 W TGP) and **~9-10 TFLOPS** on battery. Always benchmark in the power state you will train in.

- ✅ **Sizing** (`sizer_core`): Python sends four values over stdin, one per line (VRAM MiB, hours, TFLOPS, training tokens); Rust prints the smallest limit. The token count must be an integer (a value like `19348181.0` makes the sizer exit with an error). A zero token count is an error. The sizer reads its lines inside each limit function, so the order of the four lines matters. The efficiency factor is set to **0.23** (empirically calibrated from the v1 RTX 3050 GPU training run at `~3.80 TFLOPS` achieved vs. `16.6 TFLOPS` benchmark; realistic range `0.1-0.35`).
  - **Token count source:** `architecture.py` reads the exact train token count from `train.bin` (file size / 2), train only, since val is never trained on. This replaces the old characters / 3.58 estimate from `data_extractor.py`, which is no longer used by the sizing step.
  - **With the current corpus the data limit decides everything:** `4 x 44,331,193 / 20`, about **8.87M parameters** (up from ~4.52M on the initial 22.65M-token v1 corpus). By hand calculation, the time limit for a 24-hour run at `0.23` efficiency is roughly 52M parameters at 16.6 TFLOPS (about 40M on battery), so the memory, time and cap limits do not matter until the dataset grows a lot. 
  - **Tunable heuristics & v1/v2 architecture:** The `20:1` tokens-per-parameter rule and `4`-epoch multiplier in `sizer_core` are initial heuristics subject to experimental tuning across training runs. On the initial 22.65M-token run, v1 intentionally overrode the strict ~4.52M limit to **~7.08M parameters** (`d_model = 256, n_heads = 8, n_layers = 6`, ~10.9 tokens/parameter across 4 epochs) so the `9,216`-token embedding table would not starve the Transformer layers (see [docs/decisions.md](docs/decisions.md), 2026-12-08). With the expanded 44.33M-token corpus, the `~8.87M` data limit naturally supports scaling depth (e.g., `d_model = 256, n_heads = 8, n_layers = 8` at ~8.66M parameters, or deeper experimental runs).
  - **Training time is short at this size.** About 8.66M parameters over 4 epochs of 44.33M tokens is roughly 177.3M tokens processed, or about 9.2e15 FLOPs. Even at `0.23` efficiency this takes tens of minutes rather than hours, so many runs (widths, depths, vocabulary sizes, learning rates, epoch counts) are affordable. Data, not compute, is the constraint.
  - **The 4-epoch setting** in `sizer_core` is a rule of thumb, not a law: repeating data up to about 4 epochs costs little compared with fresh data, and returns diminish after that. With so little data it is worth treating as a tunable value.

- ✅ **Data** (`download_arxiv_text.py`):
  - **Current corpus** (`dataset/arxiv_texts/`): arXiv papers split 95/5 by sorted file name. Latest case-preserved encoding (`NET_MERGES = 8,952`, vocabulary size `9,216`): `train.bin` **44,331,193** tokens (88,662,386 bytes) and `val.bin` **3,098,629** tokens (6,197,258 bytes), **47,429,822** tokens (94,859,644 bytes) in total.
  - The downloader fetches the requested number of **new** papers from arXiv (categories `cs.LG`, `cs.NE`, `stat.ML`, neural-network terms, excluding clinical, survey, medical and forecasting), reads them lazily, skips existing files, skips already-quarantined IDs, uses `arxiv.Client(page_size=300)` with a 2-second request gap, and pulls HTML from ar5iv.
  - Output per paper: `[title]`, `[abstract]`, `[body]`, with `[eq]` before display equations, `[proof]` before proofs, `[section]` before top-level section titles, `[cite]` for citations, and math kept in `$...$`. **Original casing is preserved across both prose and math** (so distinctions like `\Delta` vs. `\delta` and scalar $x$ vs. matrix $X$ are retained, and arXiv text matches mixed-case source code), while prose is Unicode-normalized (`NFKC` + `UNICODE_TABLE` mapping ligatures, dashes, quotes, and zero-width/soft-hyphen characters) and authors, bibliographies, footnotes, figures (`lx@`, `lxSVG`, `\pgf`), and equation-free tables are dropped.
  - **Hardened cleanup and quarantine** (`download_arxiv_text.py` + `math_cleaner.py`): strips math font wrappers (`\mathrm`, `\mathit`, `\mathbf`) while keeping `\text`/`\mbox` wrappers intact; extracts display equations nested inside `ltx_p` into standalone `[eq]` blocks; collapses 10+ consecutive repeated delimiter/boilerplate runs (`collapse_boilerplate_runs`); validates and repairs split or glued LaTeX macros against `pylatexenc`'s macro database (`get_default_latex_context_db`), fixes `\ldot s` -> `\ldots`, and standardizes math operator/subscript spacing in `math_cleaner.py`; retries HTTP `429`/5xx and request errors with backoff; and quarantines papers with figure internals (`lx@`, `lxSVG`, `\pgf`), partial conversions (`<= 1,500` chars, `< 2` sections, or `< 8` blocks), or squished text (2+ words $\ge 25$ letters or 2+ `\text`/`\mbox`/`\textit` spans $\ge 35$ non-whitespace chars) into `dataset/arxiv_texts_quarantine/` with a `[quarantine_reason]` header.
  - **Known data issues:** a few accepted leftovers remain (glued style commands, lost control spaces, ambiguous `\dot s`); they are listed in [docs/decisions.md](docs/decisions.md), 2026-11-29. Any change to the corpus means retraining the tokenizer (see the stale-file trap).

- 🔧 **Tokenizer** (`tokenizer_core`, Rust, `src/main.rs` plus `src/tests.rs`): byte-level BPE trained from scratch.
  - **IDs** (`u16`): 0-255 raw bytes; specials `[cite]` 256, `<|endoftext|>` 257, `[title]` 258, `[abstract]` 259, `[body]` 260, `[section]` 261, `[eq]` 262, `[proof]` 263; merges from 264, in the order learned. `NET_MERGES` = 8,952, so the **vocabulary is 9,216**. (The hard ceiling for `u16` is 65,536 - 264 = 65,272 merges.)
  - **Special-token table:** `SPECIAL_TOKENS` is the single list the IDs come from (ID = 256 + position). `bpe`, `encode`, `build_vocab`, `loader` and the first free merge ID all derive from it. **Rule: only append to this list.** Inserting or reordering tags changes the IDs of existing tags without changing `merges.bin`, so nothing would notice. The two regexes in `split_text` still spell the tags out by hand, and `tests.rs` still hardcodes 264, the tag table and the toy-corpus match, so those are the remaining copies.
  - **Training:** text is split with a regex into specials, `$`, words, numbers, punctuation and whitespace runs; merges never cross chunk boundaries. Each distinct chunk is stored once with a count, pair counts are computed once and updated incrementally after each merge, and ties go to the smallest `(left, right)` ID pair, so results do not depend on visiting order. Merges are saved to `merges.bin` (6 bytes each: left, right, new ID, little-endian `u16`; not committed).
  - **Train/val separation (done):** `create_dataset` sorts the paper paths and returns the train and val text separately, and `bpe()` is called with the train text only, so the vocabulary never sees validation papers. Two fresh runs give byte-identical `merges.bin` files (SHA-256 checked).
  - **Loader check:** `loader` asserts that the file size is a multiple of 6, that the first merged ID is the first free ID (256 + number of specials), that IDs are consecutive, and that both children of each merge are smaller than the new ID. A `merges.bin` from before a change to the special-token list now fails immediately. It does not check the merge count against `NET_MERGES`, so a file cut short by a crash would load without complaint.
  - **Encode/decode:** encode splits the same way, maps specials directly, and replays merges earliest-learned first (chunks are encoded in parallel with `rayon`); unseen text falls back to raw bytes. `Tokenizer` stores `merges: HashMap<(u16, u16), u16>` and looks up adjacent pairs directly. Decode joins the bytes of each token (unknown ID is an error; invalid UTF-8 becomes a replacement character).
  - **Tests** (`tokenizer_core/src/tests.rs`, run with `cargo test --release -- --nocapture`; **3 pass**, finished in 4.15s; results in the results file):
    - `test_tokenizer_effectiveness_and_tags`: lossless round trip on a sample with all specials, on 7 edge cases (adjacent and malformed tags, empty and whitespace-only strings, nested-brace math, Unicode) and on 10 whole papers; special-token counts match the tag counts everywhere; all IDs are in range.
    - `test_train_and_val_bins`: file sizes are exactly 2 x the token count, all IDs are valid, `train.bin` starts with `[title]`, and `val.bin` ends with `<|endoftext|>` and the trailing newlines.
    - `verify_incremental_bpe`: incremental pair updates match a full recount across 40 merges on a toy corpus.
    - **What they do not prove:** end-to-end training and generation now confirm `merges.bin` is functionally valid and aligned across Rust and Python, though unit tests alone still do not verify compression optimality, rare tail merges, full `train.bin` decoding, or held-out validation compression against a baseline.
    - **Needs files:** the tests read `merges.bin`, `train.bin` and `val.bin`, so run `cargo run --release` once first. The first test trains and writes `merges.bin` if it is missing, and tests run in parallel, so a clean checkout can race.
  - **Other measurements:** the merge frequency curve in the results file (2,294,148 at merge 0, 36,816 at merge 400 down to 275 at merge 8,951) reflects the case-preserved 8,952-merge run; first 100 papers measure 3,850,919 bytes -> 1,079,038 tokens (3.57 bytes/token).
  - **To do, most important first:**
    1. Derive both regexes in `split_text` from `SPECIAL_TOKENS` (escape each entry, join with `|`), and derive the vocabulary size and tag table in `tests.rs` from it as well. Add a test that loops over `SPECIAL_TOKENS` and checks each entry encodes to exactly its own ID and decodes back.
    2. Split `bpe()` so it returns the merges and a separate function writes the file (ideally to a temp file renamed at the end). Then tests can train on tiny corpora without touching `merges.bin`, the recount test can call the real merge step, and corrupt-loader tests become easy to add.
    3. Decode all of `train.bin` and compare it to the concatenated train files; measure bytes per token on held-out (val) papers only and against an existing tokenizer; re-measure the merge frequency curve; compare vocabulary sizes by loading the first N merges of the same file (valid because each merge depends only on earlier ones).
  - **Open decisions:** vocabulary size (9,216 now; the embedding table, vocabulary x model width, takes a noticeable share of the parameter budget, so revisit once the width is chosen). Settled: single spaces are kept as standalone tokens (`32`) rather than prefixed onto words (e.g., `" attention"` encodes as `[32, 1390]`), and whitespace runs of two or more stay separate chunks. Not done: the program uses relative paths and must run from inside `tokenizer_core`.

- ✅ **Rust ingestion pipeline** (`tokenizer_core/src/main.rs`: `create_dataset`, `write_tokens`, and the encoding step in `main`): turns the cleaned arXiv papers into the two token files the training loop reads. It uses the `Tokenizer` above but is a separate stage.
  - **Split:** paper paths are sorted by file name, so the split is the same on every machine. The first 95% of papers (by count) are train and the remaining 5% are val. The split is by whole paper, never by cutting the token stream, so no paper is half in train and half in val. Because arXiv IDs are roughly chronological, val is the newest papers, and it holds about 6.5% of the tokens (newer papers are longer on average). Old-style IDs (such as `cs_...`) sort after the numeric ones and would land in val; check whether any exist. If the val skew matters, switch to every 20th paper.
  - **Format:** each paper is followed by `<|endoftext|>\n\n`, the same format the tokenizer trains on. `train.bin` and `val.bin` are flat sequences of little-endian `u16` IDs (2 bytes per token), so **file size / 2 = token count**.
  - **Verified** (see the results file): file sizes are twice the token counts, the decoded head of `train.bin` starts with `[title]` and reads like a paper, and the tail of `val.bin` ends with 257 and the newline tokens (no stray `\r`).
  - **Stale-file trap (mostly guarded):** `train.bin` and `val.bin` are only valid for the exact `merges.bin` that produced them. `main()` tracks a `retrained` flag, so deleting `merges.bin` automatically regenerates both `.bin` files. However, if you manually swap in a pre-built `merges.bin`, or only change the corpus without deleting `merges.bin`, you still need to delete the old `.bin` files manually. `create_dataset()` also reads the whole corpus at startup even when nothing needs encoding.

- ✅ **Batching** (`dataset_reader.py`): memory-maps `tokenizer_core/train.bin` and `tokenizer_core/val.bin` as little-endian `uint16` (`<u2`), samples `batch_size` random starting offsets via `torch.randint`, builds `(x, y)` pairs of shape `(batch_size, block_size)` (with `y` shifted by one token and cast to `int64`), and moves them to the active device (`cuda` or `cpu`). Running the file directly is only a sanity check.

- ✅ **Model** (`model.py`): decoder-only Transformer (~7.08M parameters at v1 dimensions: `vocab_size = 9216`, `d_model = 256`, `n_heads = 8`, `n_layers = 6`, `block_size = 512`) built on PyTorch `nn.Module` primitives rather than custom raw tensor/CUDA kernels.
  - **Architecture:** Explicit GPT/LLaMA weight initialization (`_init_weights` with $\mathcal{N}(0, 0.02)$ on `nn.Linear` and `nn.Embedding`, plus `1 / sqrt(2 * n_layers)` residual projection scaling on `out_proj` and `contraction_layer`), Rotary Position Embeddings (`precompute_rope`, `apply_rope` with `start_pos` slicing registered as module buffers), Pre-Norm `nn.RMSNorm`, causal multi-head self-attention (`CasualSelfAttention` with fused `w_qkv` projection, `F.scaled_dot_product_attention`, and optional per-layer `(k, v)` KV-caching), 4× `GELU` `MLP`, `Dropout(0.1)` across embeddings/attention/MLP, and weight-tied `token_embedding` / `lm_head` layers (`bias=False`).
  - **Verified:** End-to-end forward pass verified on CUDA using `get_batch("train", batch_size=16, block_size=512)`, producing logits of shape `torch.Size([16, 512, 9216])`.


- ✅ **Training loop** (`train.py`):
  - **Configuration & precision:** Hyperparameters structured via `@dataclass` (`ModelConfig` and `TrainConfig`); `AdamW` with decoupled weight decay (`0.1` on 2D+ matrices, `0.0` on 1D `RMSNorm` scales; `fused=True` on CUDA), `bf16` autocast, 2-step gradient accumulation (`batch_size = 32`, `grad_accum_steps = 2` → `32,768` tokens/step across `2,400` steps in v1, ~78.64M tokens total), global gradient norm clipping at `1.0`, and automatic archiving of existing `best_model.pt` checkpoints (`best_model_old1.pt`, `best_model_old2.pt`, etc.).
  - **Schedule, evaluation & checkpointing:** Linear warmup (`100` steps) + cosine decay (`6e-4` -> `6e-5`), periodic validation (`eval_interval = 200`, `eval_iters = 20`) plus a final post-loop evaluation (`step == max_steps`) reporting bits per byte (`val_bpb`) from exact disk-derived `bytes_per_token`, GPU-synchronized `time.perf_counter()` throughput logging (`tokens/sec`), and automatic best-checkpoint saving (`checkpoints/best_model.pt` with bundled `asdict(model_config)` metadata, ignored in `.gitignore`).
  - **Verified (v1 RTX 3050 GPU run):** Full `2,400`-step run (~78.64M tokens) completed in **14m 40s** at **`~89.5k` tokens/sec** (`~3.80 TFLOPS` achieved, `~0.23` real-world efficiency factor vs. the `16.6 TFLOPS` matmul benchmark), locking VRAM at `~3,300 MiB / 6,144 MiB` (`54%`) with zero thermal throttling (`54°C–61°C`). Validation loss converged from `9.20` down to **`2.5944`** (**`1.1590` BPB**) on step `2,400` and saved `checkpoints/best_model.pt`.

- ✅ **Inference (`inference.py`)**:
  - **Core engine implemented & verified:** Includes standalone Python `BPETokenizer` (reading `tokenizer_core/merges.bin` via `struct.iter_unpack("<HHH", ...)` and Unicode `regex`, keeping PyO3/`maturin` Rust bindings open for future evaluation; see [docs/decisions.md](docs/decisions.md), 2026-12-15), `load_model` (reconstructing `SLM(**checkpoint["config"])` from `checkpoints/best_model.pt` in `.eval()` mode), `sample_next_token` (sign-aware `repetition_penalty`, temperature scaling, top-$k$, and top-$p$ nucleus sampling), and KV-cached streaming `generate` (`@torch.inference_mode()` with `<|endoftext|>` ID `257` stop detection and `block_size` clamping).
  - **Verified:** End-to-end streaming generation tested on `checkpoints/best_model.pt`, producing coherent arXiv math/ML prose, LaTeX notation, and `[cite]` tags—confirming functional correctness and Rust-to-Python alignment of `merges.bin`. Qualitative outputs (both baseline and with `repetition_penalty=1.2`) are logged in [docs/samples.md](docs/samples.md).

- 🔧 **Interactive CLI (`generate.py`) & Unified Orchestrator (`main.py`)**:
  - **Interactive runner (`generate.py`):** Interactive REPL loop implemented using `inference.py` (`load_model` + streaming `generate`) with user-configurable temperature and repetition penalty controls; `argparse` CLI flags and import-safe `__main__` guards are next.
  - **Unified pipeline (`main.py`, planned):** Terminal orchestrator using `rich` to connect data downloading, Rust tokenization, hardware sizing, training, and interactive generation under one interface.


- **Post-v1 roadmap (corpus scaling & specialization matching):**
    - **Corpus scaling:** Continue expanding the dataset toward 100M tokens (settling paper licensing and adding an end-of-run summary / repeated-error stop in `download_arxiv_text.py`) to unlock larger models up to the ~60M-parameter compute limit.
    - **Dataset specialization matching:** Automatically route or match a user's target domain topic to a curated dataset/corpus slice so the pipeline generalizes beyond the hardcoded v1 neural-networks arXiv corpus.


## Measuring the efficiency factor

The factor answers: "of the speed a pure matmul benchmark reaches, how much do I keep in real training?" Now that `train.py` logs training `tokens/sec` directly, measure it during a GPU training run: tokens per second x 6 x parameters (about 8 x with gradient checkpointing) gives achieved FLOPs per second; divide by the benchmark TFLOPS (same precision and same power state). Run long enough for thermal throttling to show, put the result in `sizer_core/src/main.rs`, and rebuild with `cargo build --release`. On the v1 RTX 3050 GPU run (`~89.5k` tokens/sec at `7.08M` parameters vs. `16.6 TFLOPS` benchmark), this measured **~0.23**, which is now set as the default in `sizer_core`.

## Setup

**One-command setup (recommended):** creates `.venv`, installs Python dependencies and CUDA-enabled PyTorch via `uv`, and compiles both Rust crates (`sizer_core` and `tokenizer_core`) in release mode:

```bash
python bootstrap.py       # cross-platform (Windows / Linux / macOS)
setup.bat                 # Windows wrapper (auto-calls bootstrap.py)
./setup.sh                # Linux / macOS wrapper (auto-calls bootstrap.py)
```

Then activate your virtual environment:

```bash
.venv\Scripts\activate    # Windows
source .venv/bin/activate # Linux / macOS
```

VS Code / Cursor users: a `.vscode/settings.json` is included in the repository so new integrated terminals automatically activate `.venv` once created.

`requirements.txt` has `uv`, `regex`, `arxiv`, `requests`, `beautifulsoup4`, and `pylatexenc`. NumPy is also needed by `dataset_reader.py` (it normally comes with `torch`). On Windows, installing `torch` via `uv` with `--torch-backend=auto` ensures CUDA wheels are selected automatically instead of PyPI's CPU-only default build. (`architecture.py` only imports torch after a dedicated GPU is detected, so hardware scanning works even before PyTorch is installed.)

## Building the Rust programs

Both crates are built automatically by `python bootstrap.py` (which also falls back to `stable-x86_64-pc-windows-gnu` on Windows if MSVC `link.exe` is missing). Requires [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer (the code uses let-chains, `as_chunks`, and `is_none_or`).

Only rebuild manually with `--release` after editing Rust source files, because `architecture.py` runs the release binary of `sizer_core`:

```bash
cd sizer_core
cargo build --release
cd ../tokenizer_core
cargo build --release     # needs the regex, indexmap and rayon crates (downloaded on first build)
```

All Rust files across both `sizer_core` and `tokenizer_core` have been linted with `cargo clippy --all-targets` and re-verified (`cargo test --release -- --nocapture`, **3/3 passing** with identical outputs).

Downloaded papers are not committed to the repository (large files, unchecked copyright). An empty `dataset/arxiv_texts/` directory is tracked in Git via an internal `.gitignore` (`*` + `!.gitignore`) so `download_arxiv_text.py` works immediately on a fresh clone without manual `mkdir`, while downstream scripts (`tokenizer_core`, `dataset_reader.py`) filter strictly for `.txt` files and ignore `.gitignore`. `dataset/arxiv_texts_quarantine/`, `merges.bin`, `train.bin`, and `val.bin` are generated locally and ignored by Git.

## Running

From the project root:

```bash
python download_arxiv_text.py     # downloads and cleans arXiv papers (needs internet)
python architecture.py            # hardware detection, benchmark, token count and sizing
python train.py                   # trains the SLM using dataset_reader.py and model.py (optional check: python model.py)
python generate.py                # interactive text generation from checkpoints/best_model.pt
```

The tokenizer runs on its own from inside its folder. One `cargo run --release` does everything in order, skipping any step whose output already exists: it trains BPE on the train split and writes `merges.bin`, loads and checks it, then encodes the papers into `train.bin` and `val.bin` and prints the token counts. **Delete `merges.bin` whenever the dataset, the special-token list, or `NET_MERGES` changes** (this automatically regenerates `train.bin` and `val.bin` as well), otherwise the run only loads the existing files:

```bash
cd tokenizer_core
cargo run --release
```

To run the tokenizer tests (after the run above has produced the three `.bin` files):

```bash
cd tokenizer_core
cargo test --release -- --nocapture
```

`architecture.py` and `train.py` (via `dataset_reader.py`) read the `.bin` files from `tokenizer_core/`, so run the tokenizer step before them.

## Requirements

- Python 3.x and the Rust toolchain
- GPU detection: NVIDIA drivers (`nvidia-smi`) or ROCm tools (`amd-smi` / `rocm-smi` / `rocminfo`); without a supported GPU the script reports it and stops before sizing
- Intended training setup: a GPU with native bf16 (NVIDIA Ampere or newer, such as the RTX 3050)
- Internet access for the download script

## Contributing

Contributions are welcome! Single-GPU NVIDIA paths are verified on an RTX 3050 laptop, while community testing is open for **multi-GPU index matching** and **AMD GPUs** (`amd-smi`, `rocm-smi`). If you have one of those setups, run `architecture.py` and report your OS, GPU model, power state, and console output. Tracking issue: **[Issue #1: Help Needed: Live testing & validation of GPU detection paths (NVIDIA/AMD)](https://github.com/ojasgarg77/SLM-CREATOR/issues/1#issue-6224761352)**. For other bugs, documentation fixes or dataset cleaning improvements, feel free to open an issue or a pull request.

## License

Copyright 2026 ojasgarg77

Licensed under the Apache License, Version 2.0 (the "License"); you may not use these file except in compliance with the License. You may obtain a copy of the License at [http://apache.org](http://apache.org) or in the [LICENSE](LICENSE) file in this repository.
