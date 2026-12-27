# v2 SLM Training Report

## 1. Executive Summary

A custom ~11.80M-parameter Small Language Model (SLM) trained from scratch on neural-network arXiv literature, using a custom Rust-built BPE tokenizer and mixed-precision (`bfloat16`) PyTorch training on a single 6 GB GPU (`2026-12-27`). Compared with v1 it has twice the layers, a longer context window and about twice the training data.

* **Final Best Step:** `4,500` (of `5,400`)
* **Best Validation Loss:** `2.1224`
* **Best Validation Bits-Per-Byte (`val_bpb`):** `0.9628`
* **Total Tokens Processed:** `265,420,800` (`~265.4M`, `~5.99` epochs over `train.bin`)
* **Average Training Throughput:** `~33,998 tokens/sec` (`~2.41 TFLOPS`, `~0.15` efficiency factor vs. the `16.6 TFLOPS` matmul benchmark from v1)
* **Total Wall-Clock Time:** `~2 hours 14 minutes` (from GPU telemetry, includes startup and evaluation)

TFLOPS uses the same `6 × parameters` per token estimate as v1.

### v1 vs. v2

| Metric | v1 | v2 | Change |
| :--- | :--- | :--- | :--- |
| Layers / context | `6` / `512` | `12` / `768` | |
| Parameters | `~7.08M` | `~11.80M` | `~1.67×` |
| `train.bin` tokens | `22.6M` | `44.3M` | `~1.96×` |
| Optimizer steps | `2,400` | `5,400` | `2.25×` |
| Tokens processed | `78.6M` | `265.4M` | `~3.4×` |
| Best val loss | `2.5944` | `2.1224` | `-18.2%` |
| Best val BPB | `1.1590` | `0.9628` | `-16.9%` |
| Throughput (`tok/s`) | `~89,465` | `~33,998` | `~2.6×` slower |

> **Comparison caveat:** The two runs were validated on different data (`1.52M` vs. `3.10M` validation tokens), so the percentage improvements are not like-for-like. They also cannot be attributed to model size alone, since data and training length changed too.

---

## 2. Model & Tokenizer Architecture

### Model Hyperparameters (`ModelConfig`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Vocabulary Size** | `9,216` | `256` raw UTF-8 bytes + `8` special tokens + `8,952` BPE merges |
| **Embedding Dimension (`d_model`)** | `256` | Hidden representation width |
| **Context Window (`block_size`)** | `768` | Maximum sequence length in tokens |
| **Attention Heads (`n_heads`)** | `8` | `32` dimensions per head |
| **Transformer Layers (`n_layers`)** | `12` | Decoder-only Transformer blocks |
| **Total Parameters** | `~11.80M` | Calculated, assuming the v1 block design and weight tying |

### Custom Rust Tokenizer (`tokenizer_core`)
* **Special Tokens (`256..263`):** `[cite]`, `<|endoftext|>`, `[title]`, `[abstract]`, `[body]`, `[section]`, `[eq]`, `[proof]`.
* **Corpus:** `dataset/arxiv_texts/` after cleaning (line endings, newline joining, split commands, `66` papers quarantined), casing preserved.
* **Split:** `95/5` by sorted file name; BPE trained on the train split only.

| File | Tokens | Bytes |
| :--- | :--- | :--- |
| `train.bin` | `44,331,193` | `88,662,386` |
| `val.bin` | `3,098,629` | `6,197,258` |

Validation holds about `6.5%` of tokens despite being `5%` of papers, because the newest papers sort last and are longer on average.

## 3. Training Configuration & Schedule (`TrainConfig`)

| Hyperparameter | Value | Notes |
| :--- | :--- | :--- |
| **Micro-Batch Size** | `32` | |
| **Gradient Accumulation** | `2` | `64` sequences, `49,152` tokens per optimizer step |
| **Total Optimizer Steps** | `5,400` | Linear warmup then cosine decay |
| **Peak Learning Rate** | `5e-4` | Linear warmup over the first `250` steps |
| **Minimum Learning Rate** | `5e-5` | `10%` of peak |
| **Evaluation** | Every `300` steps | `40` random batches per split (v1 used `20`) |
| **Optimizer** | `AdamW` | `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.1` on 2D+ weights (`0.0` on 1D), `fused=True` on CUDA |
| **Precision** | `bfloat16` | `torch.amp.autocast` |
| **Gradient Clipping** | `1.0` | Global L2 norm |
| **Seed** | `1337` | |

---

## 4. Training Metrics & Loss Progression

Evaluated every `300` steps plus a final post-loop evaluation at step `5,400`. `train.py` saves `best_model.pt` whenever validation loss improves.

| Step | Throughput (`tok/s`) | Train Loss | Val Loss | Val BPB | Learning Rate | Checkpoint Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | — | `9.1703` | `9.1702` | `4.1600` | `2.00e-6` | Baseline (Random Init) |
| **300** | `33,910` | `3.6247` | `3.7996` | `1.7237` | `5.00e-4` | Saved (`best_model.pt`) |
| **600** | `33,822` | `2.9682` | `3.0494` | `1.3834` | `4.95e-4` | Saved (`best_model.pt`) |
| **900** | `33,982` | `2.6789` | `2.8194` | `1.2790` | `4.83e-4` | Saved (`best_model.pt`) |
| **1,200** | `34,014` | `2.4803` | `2.6214` | `1.1892` | `4.63e-4` | Saved (`best_model.pt`) |
| **1,500** | `34,000` | `2.3231` | `2.4964` | `1.1325` | `4.38e-4` | Saved (`best_model.pt`) |
| **1,800** | `34,012` | `2.2785` | `2.4149` | `1.0955` | `4.07e-4` | Saved (`best_model.pt`) |
| **2,100** | `34,026` | `2.2172` | `2.3597` | `1.0705` | `3.71e-4` | Saved (`best_model.pt`) |
| **2,400** | `34,005` | `2.0940` | `2.3269` | `1.0556` | `3.33e-4` | Saved (`best_model.pt`) |
| **2,700** | `34,027` | `2.1307` | `2.2820` | `1.0352` | `2.92e-4` | Saved (`best_model.pt`) |
| **3,000** | `34,027` | `2.0376` | `2.2418` | `1.0170` | `2.51e-4` | Saved (`best_model.pt`) |
| **3,300** | `34,027` | `1.9758` | `2.1677` | `0.9834` | `2.11e-4` | Saved (`best_model.pt`) |
| **3,600** | `34,027` | `2.0158` | `2.1771` | `0.9876` | `1.73e-4` | Skipped (No improvement) |
| **3,900** | `34,026` | `1.9694` | `2.1609` | `0.9803` | `1.38e-4` | Saved (`best_model.pt`) |
| **4,200** | `34,027` | `1.9556` | `2.1814` | `0.9896` | `1.08e-4` | Skipped (No improvement) |
| **4,500** | `34,027` | `1.9381` | **`2.1224`** | **`0.9628`** | `8.31e-5` | **Final Best (`best_model.pt`)** |
| **4,800** | `34,026` | `1.9455` | `2.1298` | `0.9662` | `6.49e-5` | Skipped (No improvement) |
| **5,100** | `33,989` | `1.8993` | `2.1356` | `0.9688` | `5.38e-5` | Skipped (No improvement) |
| **5,400** | `33,991` | `1.9784` | `2.1687` | `0.9838` | `5.00e-5` | Skipped (No improvement) |

### Training Dynamics Observations
* **Rapid Early Convergence:** Validation loss fell by `58.6%` (`9.17` → `3.80`) in the first `300` steps.
* **Sub-1.0 BPB:** Validation BPB first dropped below `1.0` at step `3,300`.
* **Plateau:** From step `3,300` to `5,400`, validation loss stayed between `2.12` and `2.18`. The last three evaluations did not beat step `4,500`.
* **Generalization Gap:** Validation loss minus train loss was about `0.08` to `0.18` up to step `2,100` and about `0.15` to `0.24` afterwards. This slight widening may be mild overfitting or evaluation noise. The tokenizer notes estimate a data limit of about `8.87M` parameters (assuming `4` epochs); this run used `~11.80M` parameters and `~6` epochs, which is worth watching.

---

## 5. Hardware & Telemetry Profile

`nvidia-smi` samples at roughly 1-minute intervals. Ranges cover the `134` samples from `15:37:48` to `17:50:49`.

* **GPU Memory:** `6,144 MiB` total (v1 ran on an RTX 3050 Laptop GPU)
* **Compute Utilization:** `99% – 100%` (mean `99.8%`)
* **VRAM Footprint:** `5,985 – 5,993 MiB` (`~97.5%`, about `150 MiB` headroom)
* **Thermal Envelope:** `53°C – 63°C`; throughput stayed flat at `~34.0k tok/s`
* **Power Draw:** `24.5 W – 45.5 W` (mean `34.7 W`)

**Telemetry anomaly:** From `17:51:49` onwards, utilization reads `[Unknown Error]`, memory `0 MiB` and power `3.10 W`. The log reaches step `5,400`, and the timing suggests this began after training finished. The files do not show the cause.

*(For setup and VRAM troubleshooting notes, see [docs/troubleshooting.md](troubleshooting.md).)*

---

## 6. Raw Logs

### Training Output (`python train.py`)
Columns: `tok_per_sec step train_loss val_loss val_bpb lr`

```text
0 0 9.17028522491455 9.17022705078125 4.159998180190029 2e-06
33909.8865067437 300 3.624741315841675 3.7996017932891846 1.7236581447765973 0.0004998953488152541
33821.80076561464 600 2.9681999683380127 3.0494396686553955 1.3833532585351838 0.0004948911459331531
33981.85181109287 900 2.6789050102233887 2.8193583488464355 1.2789787576203508 0.0004825431044769154
34013.54662938605 1200 2.480289936065674 2.621401309967041 1.1891771728903489 0.00046326361951036445
34000.129953834854 1500 2.323094129562378 2.49636173248291 1.1324539956009272 0.00043769657973936904
34011.94137633973 1800 2.2785491943359375 2.414855718612671 1.0954794618737769 0.0004066958631684295
34025.61629746126 2100 2.217158079147339 2.3596909046173096 1.07045439711143 0.0003712968196167184
34004.99224263355 2400 2.094043016433716 2.3268513679504395 1.0555570110362593 0.0003326816925093606
34026.75492845062 2700 2.130661964416504 2.2819666862487793 1.0351954438511364 0.0002921401347734566
34027.02961612404 3000 2.037574291229248 2.241842031478882 1.0169932237862247 0.0002510261375135279
34026.69545775818 3300 1.9757999181747437 2.1677005290985107 0.9833595402066427 0.000210712809945651
34026.892126482955 3600 2.0157997608184814 2.177138566970825 0.9876410285663064 0.00017254652083237144
34026.144142559984 3900 1.9693797826766968 2.1608734130859375 0.9802624751033494 0.00013780193298483777
34027.01340154782 4200 1.9556077718734741 2.1814310550689697 0.9895882805348656 0.0001076394325722809
34027.057019970525 4500 1.9381061792373657 2.1223511695861816 0.9627871757494291 8.306637499813067e-05
34025.93190491105 4800 1.945473313331604 2.129793405532837 0.9661632849584145 6.490344163785453e-05
33989.1721072195 5100 1.8993107080459595 2.135634422302246 0.9688130142395593 5.3757231043043205e-05
33991.46324971973 5400 1.9784114360809326 2.168734312057495 0.9838285073548139 5.000004186371799e-05
```
