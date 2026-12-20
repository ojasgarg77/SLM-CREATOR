# Engineering & Troubleshooting Log

During environment setup, tokenizer compilation, and GPU tuning, the following technical issues were encountered and resolved:

### 1. CPU-Only PyTorch Installed by Default on Windows
* **Symptom:** Running `pip install -r requirements.txt` installed `torch-2.15.0` (`126.7 MB` wheel) without CUDA support, leaving GPU acceleration unavailable.
* **Root Cause:** PyPI's default Windows index serves CPU-only PyTorch binaries unless an explicit CUDA wheel index or backend resolver is specified.
* **Resolution:** Switched package management to **`uv`** with automatic hardware detection (`uv pip install torch --torch-backend=auto`), now automated inside `bootstrap.py` (`setup.bat` / `setup.sh`), which resolved the matching CUDA build and enabled GPU training.

### 2. `cargo` Not Recognized After Rust Installation
* **Symptom:** Running `cargo build --release` returned `'cargo' is not recognized as an internal or external command` immediately after installing Rust via `rustup`.
* **Root Cause:** Active terminal sessions inside VS Code cached the pre-installation `PATH` environment variable without `%USERPROFILE%\.cargo\bin`.
* **Resolution:** Injected `%USERPROFILE%\.cargo\bin` into the active session `PATH` and reloaded the editor environment so `rustc` and `cargo` resolved properly. `bootstrap.py` now prepends `~/.cargo/bin` to `PATH` automatically at startup.

### 3. Missing MSVC Linker (`link.exe` Not Found) During Rust Build
* **Symptom:** Compiling `tokenizer_core` failed with `error: linker 'link.exe' not found` when building native dependencies (`rayon-core`, `crossbeam`).
* **Root Cause:** Rust's default Windows target (`x86_64-pc-windows-msvc`) requires the ~6 GB Microsoft Visual Studio C++ Build Tools linker, which was not installed.
* **Resolution:** Switched Rust's default toolchain to the self-contained GNU target (`rustup toolchain install stable-x86_64-pc-windows-gnu` and `rustup default stable-x86_64-pc-windows-gnu`), which bundles its own linker and compiled `tokenizer_core --release` cleanly without Visual Studio. `bootstrap.py` now checks for MSVC (`link.exe` / `vswhere.exe`) on Windows and configures this GNU toolchain automatically if missing.

### 4. Windows Task Manager Reporting `0%` GPU Utilization During Active Training
* **Symptom:** Windows Task Manager showed `0%` GPU usage while the training script was running.
* **Root Cause:** Task Manager's default GPU graph monitors 3D graphics rendering engines rather than CUDA compute queues.
* **Resolution:** Verified actual compute load via `nvidia-smi` (and Task Manager's **CUDA** graph view), confirming `99%–100%` compute saturation.

### 5. System RAM Spillover & Power Throttling at `batch_size = 64`
* **Symptom:** Increasing `batch_size` from `16` to `64` pushed VRAM usage to `5,991 MiB / 6,144 MiB` (`97.5%`), causing GPU power draw to drop from `~43 W` down to `28.77 W` despite `100%` utilization.
* **Root Cause:** With less than `155 MiB` of VRAM remaining for Windows WDDM desktop compositing, the NVIDIA driver paged overflow tensors into slower system RAM over the PCIe bus, starving the GPU cores.
* **Resolution:** Tuned `TrainConfig` to **`batch_size = 32`** and **`grad_accum_steps = 2`**. This preserved the exact effective batch size (`64` sequences / `32,768` tokens per step) while locking VRAM at a steady `3,297–3,304 MiB` (`~54%` capacity) and sustaining `~42–50 W` at `~89,465 tokens/sec`.
