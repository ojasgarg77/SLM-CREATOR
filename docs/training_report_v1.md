# v1 SLM Training Report

## 1. Executive Summary

A custom ~7.08M-parameter Small Language Model (SLM) trained **from scratch** (random weight initialization) on neural-network arXiv literature using a custom Rust-built Byte-Pair Encoding (BPE) tokenizer and mixed-precision (`bfloat16`) PyTorch training on a single consumer GPU (`2026-12-17`).

* **Final Best Step:** `2,400`
* **Best Validation Loss:** `2.5944`
* **Best Validation Bits-Per-Byte (`val_bpb`):** `1.1590`
* **Total Tokens Processed:** `78,643,200` tokens (`~78.64M`, ~3.47 epochs over `train.bin`)
* **Average Training Throughput:** `~89,465 tokens/sec` (`~3.80 TFLOPS` achieved, `~0.23` real-world efficiency factor vs. `16.6 TFLOPS` matmul benchmark)
* **Total Wall-Clock Training Time:** `~14 minutes 40 seconds`

---

## 2. Model & Tokenizer Architecture

### Model Hyperparameters (`ModelConfig`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Vocabulary Size** | `9,216` | `256` raw UTF-8 bytes + `8` special structural tokens + `8,952` BPE merges |
| **Embedding Dimension (`d_model`)** | `256` | Hidden representation width |
| **Context Window (`block_size`)** | `512` | Maximum sequence length in tokens |
| **Attention Heads (`n_heads`)** | `8` | `32` dimensions per head (`RoPE` positional embeddings) |
| **Transformer Layers (`n_layers`)** | `6` | Pre-Norm (`RMSNorm`) decoder-only Transformer blocks with `4×` `GELU` MLP |
| **Total Parameters** | `~7.08M` | Weight-tied embeddings/LM head (`~81 MB` checkpoint including FP32 master weights + AdamW states) |

### Custom Rust Tokenizer (`tokenizer_core`)
* **Algorithm:** Regex pre-tokenization paired with incremental byte-level BPE pair-merging in Rust (`rayon` parallel encoding, `IndexMap` frequency tracking).
* **Structural Special Tokens (`256..263`):** `[cite]`, `<|endoftext|>`, `[title]`, `[abstract]`, `[body]`, `[section]`, `[eq]`, `[proof]`.
* **Dataset Split:** `95%` training (`train.bin`, `22,648,574` tokens) and `5%` validation (`val.bin`, `1,523,201` tokens), serialized as little-endian unsigned 16-bit integers (`uint16`).

---

## 3. Training Configuration & Schedule (`TrainConfig`)

| Hyperparameter | Value | Notes |
| :--- | :--- | :--- |
| **Micro-Batch Size** | `32` | Tuned to saturate GPU compute while staying safely within 6 GB VRAM |
| **Gradient Accumulation** | `2` | Effective batch size of `64` sequences (`32,768` tokens per optimizer step) |
| **Total Optimizer Steps** | `2,400` | Linear warmup followed by cosine decay |
| **Peak Learning Rate** | `6e-4` | Linear warmup over the first `100` steps |
| **Minimum Learning Rate** | `6e-5` | Decayed to `10%` of peak LR |
| **Optimizer** | `AdamW` | `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.1` on 2D+ weights (`0.0` on 1D norms), `fused=True` |
| **Precision** | `bfloat16` | Automatic Mixed Precision (`torch.amp.autocast`) with FP32 master weights |
| **Gradient Clipping** | `1.0` | Global L2 norm clipping (`torch.nn.utils.clip_grad_norm_`) |

---

## 4. Training Metrics & Loss Progression

Evaluated every `200` steps across `20` random validation batches (`eval_iters = 20`) plus a final post-loop evaluation at step `2,400`:

| Step | Throughput (`tok/s`) | Train Loss | Val Loss | Val BPB | Learning Rate | Checkpoint Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | — | `9.1972` | `9.1972` | `4.1086` | `6.00e-6` | Baseline (Random Init) |
| **200** | `89,151` | `3.9882` | `3.9813` | `1.7785` | `5.97e-4` | Saved (`best_model.pt`) |
| **400** | `89,480` | `3.3435` | `3.4415` | `1.5374` | `5.78e-4` | Saved (`best_model.pt`) |
| **600** | `89,484` | `3.0539` | `3.1923` | `1.4260` | `5.39e-4` | Saved (`best_model.pt`) |
| **800** | `89,446` | `2.9352` | `2.9788` | `1.3307` | `4.86e-4` | Saved (`best_model.pt`) |
| **1,000** | `89,471` | `2.7555` | `2.9075` | `1.2988` | `4.20e-4` | Saved (`best_model.pt`) |
| **1,200** | `89,444` | `2.6817` | `2.7681` | `1.2366` | `3.48e-4` | Saved (`best_model.pt`) |
| **1,400** | `89,493` | `2.6884` | `2.7532` | `1.2299` | `2.75e-4` | Saved (`best_model.pt`) |
| **1,600** | `89,505` | `2.5695` | `2.7548` | `1.2306` | `2.06e-4` | Skipped (No improvement) |
| **1,800** | `89,469` | `2.5242` | `2.6220` | `1.1713` | `1.46e-4` | Saved (`best_model.pt`) |
| **2,000** | `89,455` | `2.4257` | `2.7459` | `1.2266` | `9.93e-5` | Skipped (Batch variance) |
| **2,200** | `89,502` | `2.4313` | `2.6181` | `1.1696` | `7.00e-5` | Saved (`best_model.pt`) |
| **2,400** | `89,417` | **`2.3549`** | **`2.5944`** | **`1.1590`** | `6.00e-5` | **Final Best (`best_model.pt`)** |

### Training Dynamics Observations
* **Rapid Early Convergence:** Validation loss dropped by `56.7%` (`9.20` -> `3.98`) within the first `200` steps as the model learned token frequencies, punctuation, and arXiv structural boundaries (`[title]`, `[abstract]`, `[section]`, `[eq]`).
* **Steady Generalization:** Between steps `400` and `1,800`, training and validation losses tracked closely together with minimal overfitting, reducing bits-per-byte from `1.54` down to `1.17`.
* **Late-Stage Cosine Refinement:** During the final learning rate decay (`1,800` -> `2,400`), validation loss reached its global minimum of `2.5944` (`1.1590` BPB) on the final step despite minor stochastic batch variance at step `2,000`.

---

## 5. Hardware & Telemetry Profile

Training was executed on a laptop GPU monitored via `nvidia-smi` at 1-second intervals:

* **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`6,144 MiB` GDDR6 VRAM)
* **Driver / CUDA:** NVIDIA Driver `617.71` / CUDA `13.4`
* **Compute Utilization:** `98% – 100%` sustained across the entire run
* **VRAM Footprint:** `3,297 MiB – 3,304 MiB` (`~53.7%` of total capacity, leaving `~2.8 GB` headroom)
* **Thermal Envelope:** `54°C – 61°C` (zero thermal throttling; throughput remained flat at `~89.4k tok/s` from step 200 to step `2,400`)
* **Power Draw:** `41 W – 50 W` sustained

*(For setup, Rust toolchain, and batch-size VRAM troubleshooting notes encountered prior to this run, see [docs/troubleshooting.md](troubleshooting.md).)*

---

## 6. Raw Logs

### Training Output (`python train.py`)
Columns: `tok_per_sec step train_loss val_loss val_bpb lr`

```text
0 0 9.197196960449219 9.19719409942627 4.108575790916188 5.999999999999999e-06
89151.46430443712 200 3.9882171154022217 3.981299638748169 1.778528444144121 0.0005974852054298093
89479.62603011508 400 3.343472719192505 3.4414970874786377 1.5373875407288997 0.0005776470514064723
89484.49969966427 600 3.0538604259490967 3.1922597885131836 1.4260481124584141 0.0005394420484901932
89445.63946717953 800 2.935182571411133 2.978849172592163 1.3307132004603826 0.000485703686971014
89470.8249586979 1000 2.755537986755371 2.9074578285217285 1.2988212185409131 0.00042041749528616616
89443.5513668965 1200 2.6817100048065186 2.7680633068084717 1.2365508183399263 0.00034842545160846116
89492.95785764298 1400 2.6884491443634033 2.7532341480255127 1.2299263280751054 0.0002750668764757889
89505.04177616691 1600 2.569493055343628 2.754762887954712 1.2306092476477288 0.00020578243981258888
89469.3899982548 1800 2.5242481231689453 2.6219825744628906 1.1712935503138224 0.0001457106513309634
89455.3185145755 2000 2.425682544708252 2.745897054672241 1.2266486975498538 9.930676077244806e-05
89502.31675196622 2200 2.4312961101531982 2.618102550506592 1.1695602638002738 7.001233241609422e-05
89416.7416454202 2400 2.3549256324768066 2.5944337844848633 1.1589869391507701 6.000025187077257e-05
```
