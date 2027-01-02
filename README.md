# SLM Creation

A from-scratch, locally-trainable, hyperspecialized small language model (SLM) trainer.

This project trains a small text-only language model **from scratch** (random weight initialization, no fine-tuning of existing pretrained models) in PyTorch. The model is sized to fit what the user's own hardware can realistically train, capped at 100M parameters.

The v1 target is a model hyperspecialized in **neural networks**, built for my own use.

## About this project

This is an open-ended personal learning project (roughly a 5–6 month effort, with no fixed deadline). All core systems, ML components, and data pipelines (`sizer_core`, `tokenizer_core`, `architecture.py`, `dataset_reader.py`, `model.py`, `train.py`, `inference.py`, and the core `download_arxiv_text.py` / `math_cleaner.py` architecture) are handwritten by me, with heavy AI assistance used specifically for edge-case HTML/LaTeX regexes, Unicode normalization tables, and `pylatexenc` macro rules. Design decisions and dropped ideas are logged in [docs/decisions.md](docs/decisions.md), tokenizer tests in [docs/tokenizer_tests_results.md](docs/tokenizer_tests_results.md), troubleshooting notes in [docs/troubleshooting.md](docs/troubleshooting.md), the GPU run reports in [docs/training_report_v1.md](docs/training_report_v1.md) and [docs/training_report_v2.md](docs/training_report_v2.md), and qualitative v1 generation samples in [docs/samples.md](docs/samples.md).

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
  - **Tunable heuristics & v1/v2 architecture:** The `20:1` tokens-per-parameter rule and `4`-epoch multiplier in `sizer_core` are initial heuristics subject to experimental tuning across training runs. On the initial 22.65M-token run, v1 intentionally overrode the strict ~4.52M limit to **~7.08M parameters** (`n_layers = 6`, `block_size = 512`) so the `9,216`-token embedding table would not starve the Transformer layers (see [docs/decisions.md](docs/decisions.md), 2026-12-08). On the expanded 44.33M-token corpus, v2 again went past the `~8.87M` limit, to **~11.80M parameters** (`n_layers = 12`, `block_size = 768`) trained for ~6 epochs.
  - **Training time is still short.** The v2 run (~11.80M parameters, ~265.4M tokens) took about 2 hours 14 minutes of wall-clock time, so many runs (widths, depths, vocabulary sizes, learning rates, epoch counts) are affordable. Data, not compute, is the tighter constraint.
  - **The 4-epoch setting** in `sizer_core` is a rule of thumb, not a law: repeating data up to about 4 epochs costs little compared with fresh data, and returns diminish after that. With so little data it is worth treating as a tunable value.

- ✅ **Data** (`download_arxiv_text.py` + `math_cleaner.py`):
  - **Current corpus** (`dataset/arxiv_texts/`): arXiv papers (`cs.LG`, `cs.NE`, `stat.ML` neural-network terms, excluding clinical/survey/medical/forecasting) split 95/5 by sorted filename. Latest case-preserved encoding (`NET_MERGES = 8,952`, vocab `9,216`): `train.bin` **44,331,193** tokens (`88.66 MB`) and `val.bin` **3,098,629** tokens (`6.20 MB`), **47,429,822** tokens total.
  - **Format & casing:** Outputs `[title]`, `[abstract]`, `[body]`, `[section]`, `[eq]`, `[proof]`, `[cite]`, and `$...$` math. **Original casing is preserved across prose and math** (retaining `\Delta` vs. `\delta` and aligning with mixed-case code), while prose is Unicode-normalized (`NFKC` + ligature/dash/quote mapping) and authors, bibliographies, footnotes, figures, and equation-free tables are dropped.
  - **Cleanup & quarantine:** `math_cleaner.py` strips pure math-font wrappers (`\mathrm`, `\mathbf`, `\mathit`), repairs split/glued macros via `pylatexenc`'s macro database, fixes `\ldot s` -> `\ldots`, and normalizes operator spacing. `download_arxiv_text.py` retries HTTP `429`/5xx errors, skips existing/quarantined IDs, and routes figure internals (`lx@`, `lxSVG`, `\pgf`), partial conversions (`<= 1,500` chars, `< 2` sections, or `< 8` blocks), or squished text to `dataset/arxiv_texts_quarantine/` (see [docs/decisions.md](docs/decisions.md), 2026-11-29 & 2026-12-18).

- 🔧 **Specialization matching (`specialization_matching/`)**:
  - **Dataset router (`dataset_matcher.py` & `api_use/`):** Connects Options `1` (`AR5IV` -> `download_arxiv_text.py`), `3` (`PICK_OWN` -> `choose_own.py`), and `4` (`API_USE` -> `api_use/orchestrator.py`, adapted from my [Prompt Relay Orchestrator](https://github.com/ojasgarg77/PROMPT-RELAY-ORCHESTRATOR)). Selecting Option `4` checks for `api_use/.env` and LangChain packages, auto-running `api_use/setup.py` on first launch before routing across OpenRouter and NVIDIA model fallback pools (`api_use/config.py`).
  - **OSINT-inspired Hugging Face catalog browser (`choose_own.py` + `datasets.json`):** Zero-dependency standard-library terminal UI modeled after lightweight OSINT reconnaissance tools—supporting tree navigation (`ROOT ──▶ category ──▶ dataset`), live `/<term>` pivoting across category names, dataset IDs, and licenses, download-count formatting, one-key browser opening (`o`), and cross-platform clipboard copy for dataset IDs (`c`), URLs (`u`), and `huggingface-cli download` commands (`d`). Selecting a dataset with `[s]` returns its ID to `download_picked()`, which prompts for amount/config and calls `hf_downloader.py`.
  - **Reusable HF download helper (`hf_downloader.py` + `constants.py`):** Decoupled from `choose_own.py` so any script can import `download_files_from_hf()` or invoke the CLI with a `repo_id`, supporting streaming row caps (`datasets.load_dataset`), byte budgets, and `constants.py` allowlist/boilerplate filtering (`ALLOWED_EXTENSIONS`, `BOILERPLATE_BASENAMES`, `BOILERPLATE_DIR_PARTS`)
  - **In progress:** Finishing the LLM dataset-selection loop inside `api_use/orchestrator.py` and wiring `OWN_CHOICE` (Option `2`), `API_USE` downloads (Option `4`), and `OWN_MODEL` (Option `5`) into `tokenizer_core` and `main.py`

- ✅ **Tokenizer** (`tokenizer_core`, Rust, `src/main.rs` plus `src/tests.rs`): byte-level BPE trained from scratch.
  - **IDs & vocabulary (`u16`):** `0–255` raw bytes; specials `[cite]` `256`, `<|endoftext|>` `257`, `[title]` `258`, `[abstract]` `259`, `[body]` `260`, `[section]` `261`, `[eq]` `262`, `[proof]` `263`; learned merges starting at `FIRST_MERGE_ID` (`264`) in merge order. `NET_MERGES = 8,952` yields a **9,216-token vocabulary** (the `u16` ceiling is `65,536-SPECIAL_TOKENS.len()` merges).
  - **Special tokens & regex splitting:** `SPECIAL_TOKENS` derives IDs (`256 + position`) across `bpe`, `encode`, `build_vocab`, and `loader`, and `split_text` compiles `SPECIAL_REGEX` dynamically from it at runtime (only `tests.rs` still references `SPECIAL_TOKENS` directly for assertions). **Rule: only append to `SPECIAL_TOKENS`**—inserting or reordering shifts existing tag IDs silently without invalidating `merges.bin`.
  - **Deterministic train-only BPE:** `split_text` isolates specials and chunks the rest with `\$| ?\p{L}+| ?\p{N}+|[^\s\p{L}\p{N}$]+|\s+` so merges never cross chunk boundaries. Deduplicated chunks are weighted by frequency, pair counts update incrementally via `IndexMap` + `adjust_pairs`, and ties break toward the lexicographically smaller `(left, right)` pair. `bpe()` trains on the 95% train split and writes 6-byte little-endian `(left, right, merged_id)` records to `merges.bin`.
  - **Loader validation & parallel encode/decode:** `loader` checks that `merges.bin` is a multiple of 6 bytes, `merged_id` increments consecutively from `FIRST_MERGE_ID`, and both children are smaller than `merged_id` (catching mismatched special-token counts, though not truncated files). `Tokenizer::encode` replays merges in parallel over chunks with `rayon` (`HashMap<(u16, u16), u16>` lookups + `apply_merge`); `Tokenizer::decode` concatenates token byte slices with `from_utf8_lossy` and errors on unknown IDs.
  - **Tests & measurements** (`tokenizer_core/src/tests.rs`, `cargo test --release -- --nocapture`; **3/3 pass** in `4.15s`, see [docs/tokenizer_tests_results.md](docs/tokenizer_tests_results.md)):
    - `test_tokenizer_effectiveness_and_tags`: lossless round trips on specials, 8 dynamic cases from `build_dynamic_cases()` (packed, spaced, interleaved, broken tags, math-wrapped, Unicode/math symbols, empty, and whitespace strings), and up to 100 `.txt` papers with exact special-token counts and ID bounds.
    - `test_train_and_val_bins`: verifies `2 × token_count` byte sizes, ID bounds, `[title]` prefix on `train.bin`, and `<|endoftext|>\n\n` suffix on `val.bin`.
    - `verify_incremental_bpe`: confirms incremental `IndexMap` updates match full pair recounts across 40 merges on a toy corpus.
    - **Metrics & scope:** Merge frequencies decay from `2,294,148` (merge `0`) and `36,816` (merge `400`) to `275` (merge `8,951`), averaging **3.57 bytes/token** on the first 100 papers (`3,850,919` bytes -> `1,079,038` tokens). Tests still expect prior `merges.bin` / `.bin` artifacts for the bin checks and do not yet measure held-out val B/T or full `train.bin` decoding.
  - **Follow-ups:** Logged in [docs/decisions.md](docs/decisions.md).

- ✅ **Rust ingestion pipeline** (`tokenizer_core/src/main.rs`: `create_dataset`, `write_tokens`, and the encoding step in `main`): turns the cleaned arXiv papers into the two token files the training loop reads. It uses the `Tokenizer` above but is a separate stage.
  - **Split:** paper paths are sorted by file name, so the split is the same on every machine. The first 95% of papers (by count) are train and the remaining 5% are val. The split is by whole paper, never by cutting the token stream, so no paper is half in train and half in val. Because arXiv IDs are roughly chronological, val is the newest papers, and it holds about 6.5% of the tokens (newer papers are longer on average). Old-style IDs (such as `cs_...`) sort after the numeric ones and would land in val; check whether any exist. If the val skew matters, switch to every 20th paper.
  - **Format:** Train papers are followed by `<|endoftext|>\n\n\n` and val papers by `<|endoftext|>\n\n` (matching the test expectations noted in `tokenizer_core/src/tests.rs`). `train.bin` and `val.bin` are flat sequences of little-endian `u16` IDs (2 bytes per token), so **file size / 2 = token count**.
  - **Dynamic special-token sender (`special_tokens.py`):** Companion script to `tokenizer_core/src/python_receiver.rs` that locates the release `tokenizer_core` binary (`.exe` on Windows), serializes the special-token list as a newline-terminated JSON array, and pipes it into the binary over `stdin` via `subprocess.run`. Currently unused while `python_receiver::read_python_file()` remains commented out in `main.rs`.
  - **Verified** (see the results file): file sizes are twice the token counts, the decoded head of `train.bin` starts with `[title]` and reads like a paper, and the tail of `val.bin` ends with 257 and the newline tokens (no stray `\r`).
  - **Stale-file trap (mostly guarded):** `train.bin` and `val.bin` are only valid for the exact `merges.bin` that produced them. `main()` tracks a `retrained` flag, so deleting `merges.bin` automatically regenerates both `.bin` files. However, if you manually swap in a pre-built `merges.bin`, or only change the corpus without deleting `merges.bin`, you still need to delete the old `.bin` files manually. `create_dataset()` also reads the whole corpus at startup even when nothing needs encoding.

- ✅ **Batching** (`dataset_reader.py`): memory-maps `tokenizer_core/train.bin` and `tokenizer_core/val.bin` as little-endian `uint16` (`<u2`), samples `batch_size` random starting offsets via `torch.randint`, builds `(x, y)` pairs of shape `(batch_size, block_size)` (with `y` shifted by one token and cast to `int64`), and moves them to the active device (`cuda` or `cpu`). Running the file directly is only a sanity check.

- ✅ **Model** (`model.py`): decoder-only Transformer (~11.80M parameters at v2 dimensions: `vocab_size = 9216`, `d_model = 256`, `n_heads = 8`, `n_layers = 12`, `block_size = 768`; v1 was ~7.08M with `n_layers = 6`, `block_size = 512`) built on PyTorch `nn.Module` primitives rather than custom raw tensor/CUDA kernels.
  - **Architecture:** Explicit GPT/LLaMA weight initialization (`_init_weights` with $\mathcal{N}(0, 0.02)$ on `nn.Linear` and `nn.Embedding`, plus `1 / sqrt(2 * n_layers)` residual projection scaling on `out_proj` and `contraction_layer`), Rotary Position Embeddings (`precompute_rope`, `apply_rope` with `start_pos` slicing registered as module buffers), Pre-Norm `nn.RMSNorm`, causal multi-head self-attention (`CasualSelfAttention` with fused `w_qkv` projection, `F.scaled_dot_product_attention`, and optional per-layer `(k, v)` KV-caching), 4× `GELU` `MLP`, `Dropout(0.1)` across embeddings/attention/MLP, and weight-tied `token_embedding` / `lm_head` layers (`bias=False`).
  - **Verified:** End-to-end forward pass verified on CUDA using `get_batch("train", batch_size=16, block_size=512)`, producing logits of shape `torch.Size([16, 512, 9216])`.


- ✅ **Training loop** (`train.py`):
  - **Configuration & precision:** Hyperparameters structured via `@dataclass` (`ModelConfig` and `TrainConfig`); `AdamW` with decoupled weight decay (`0.1` on 2D+ matrices, `0.0` on 1D `RMSNorm` scales; `fused=True` on CUDA), `bf16` autocast, 2-step gradient accumulation (`batch_size = 32`, `grad_accum_steps = 2` → `49,152` tokens/step across `5,400` steps, ~265.4M tokens total), global gradient norm clipping at `1.0`, and automatic archiving of existing `best_model.pt` checkpoints (`best_model_old1.pt`, `best_model_old2.pt`, etc.).
  - **Schedule, evaluation & checkpointing:** Linear warmup (`250` steps) + cosine decay (`5e-4` -> `5e-5`), periodic validation (`eval_interval = 300`, `eval_iters = 40`) plus a final post-loop evaluation (`step == max_steps`) reporting bits per byte (`val_bpb`) from exact disk-derived `bytes_per_token`, GPU-synchronized `time.perf_counter()` throughput logging (`tokens/sec`), and automatic best-checkpoint saving (`models/best_model.pt` with bundled `asdict(model_config)` metadata).
  - **Verified (v2 RTX 3050 GPU run):** Full `5,400`-step run (~265.4M tokens, ~6 epochs) at **`~34.0k` tokens/sec** (`~2.41 TFLOPS` achieved, `~0.15` of the `16.6 TFLOPS` matmul benchmark), using `~5,990 MiB / 6,144 MiB` of VRAM (`~97.5%`) at `53°C–63°C`. Best validation loss was **`2.1224`** (**`0.9628` BPB**) at step `4,500`.
  - **Earlier (v1 run):** `2,400` steps (~78.64M tokens) in 14m 40s at `~89.5k` tokens/sec, best validation loss `2.5944` (`1.1590` BPB). v1 and v2 used different validation data, so their scores are not directly comparable.

- ✅ **Inference (`inference.py`)**:
  - **Core engine implemented & verified:** Includes standalone Python `BPETokenizer` (reading `tokenizer_core/merges.bin` via `struct.iter_unpack("<HHH", ...)` and Unicode `regex`, keeping PyO3/`maturin` Rust bindings open for future evaluation; see [docs/decisions.md](docs/decisions.md), 2026-12-15), `load_model` (reconstructing `SLM(**checkpoint["config"])` from `models/best_model.pt` in `.eval()` mode), `sample_next_token` (sign-aware `repetition_penalty`, temperature scaling, top-$k$, and top-$p$ nucleus sampling), and KV-cached streaming `generate` (`@torch.inference_mode()` with `<|endoftext|>` ID `257` stop detection and `block_size` clamping).
  - **Verified:** End-to-end streaming generation tested on a v1 checkpoint, producing coherent arXiv math/ML prose, LaTeX notation, and `[cite]` tags. Qualitative v1 outputs (both baseline and with `repetition_penalty=1.2`) are logged in [docs/samples.md](docs/samples.md). Python prompt encoding has not yet been compared token-for-token with the Rust encoder.

- 🔧 **Interactive CLI (`generate.py`) & Unified Orchestrator (`main.py`)**:
  - **Interactive runner (`generate.py`):** Interactive REPL loop implemented using `inference.py` (`load_model` + streaming `generate`) with user-configurable temperature and repetition penalty controls; `argparse` CLI flags and import-safe `__main__` guards are next.
  - **Unified pipeline (`main.py`, planned):** Terminal orchestrator using `rich` to connect data downloading, Rust tokenization, hardware sizing, training, and interactive generation under one interface.


- **Post-v1 roadmap (corpus scaling & specialization matching):**
    - **Corpus scaling:** Continue expanding the dataset toward 100M tokens (settling paper licensing and adding an end-of-run summary / repeated-error stop in `download_arxiv_text.py`) to unlock larger models up to the ~60M-parameter compute limit.
    - **Dataset specialization matching:** Finish wiring custom `.txt` ingestion (`OWN_CHOICE`) and LLM-powered dataset routing (`API_USE` in `specialization_matching/dataset_matcher.py`) so users can automatically select, download, and tokenize corpora beyond the v1 arXiv neural-networks corpus.


## Measuring the efficiency factor

The factor answers: "of the speed a pure matmul benchmark reaches, how much do I keep in real training?" Now that `train.py` logs training `tokens/sec` directly, measure it during a GPU training run: tokens per second x 6 x parameters (about 8 x with gradient checkpointing) gives achieved FLOPs per second; divide by the benchmark TFLOPS (same precision and same power state). Run long enough for thermal throttling to show, put the result in `sizer_core/src/main.rs`, and rebuild with `cargo build --release`. On the v1 RTX 3050 GPU run (`~89.5k` tokens/sec at `7.08M` parameters vs. `16.6 TFLOPS` benchmark), this measured **~0.23**, which is now set as the default in `sizer_core`. The longer v2 run (`~34.0k` tokens/sec at `~11.80M` parameters) measured **~0.15** by the same formula, so the factor depends on the model configuration.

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

Optional AI routing dependencies (`langchain-openai`, `python-dotenv`, and `pydantic`) are isolated inside `specialization_matching/api_use/requirements.txt` and installed on demand—along with generating `api_use/.env`—the first time you select Option `4` in `dataset_matcher.py`.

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
python specialization_matching/dataset_matcher.py   # choose arXiv, custom .txt, HF catalog, or AI dataset routing
python download_arxiv_text.py     # downloads and cleans arXiv papers (needs internet)
python architecture.py            # hardware detection, benchmark, token count and sizing
python train.py                   # trains the SLM using dataset_reader.py and model.py (optional check: python model.py)
python generate.py                # interactive text generation from models/best_model.pt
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

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request (note: PRs must be human-reviewed, comment out replaced code rather than deleting it outright, and documentation-only changes should be opened as issues rather than PRs).

Single-GPU NVIDIA paths are verified on an RTX 3050 laptop, while community testing is open for **multi-GPU index matching** and **AMD GPUs** (`amd-smi`, `rocm-smi`). If you have one of those setups, run `architecture.py` and report your OS, GPU model, power state, and console output. Tracking issue: **[Issue #1: Help Needed: Live testing & validation of GPU detection paths (NVIDIA/AMD)](https://github.com/ojasgarg77/SLM-CREATOR/issues/1#issue-6224761352)**. For bugs, `tokenizer_core`/pipeline improvements, or dataset cleaning fixes, feel free to open an issue or a pull request.

## License

Copyright 2026 ojasgarg77

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at [http://apache.org](http://apache.org) or in the [LICENSE](LICENSE) file in this repository.
