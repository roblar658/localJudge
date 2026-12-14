# LocalJudge

**LocalJudge** is a 100% pure native Rust desktop competitive programming judge (`egui` / `eframe` — **zero HTML, CSS, JavaScript, or browser**) featuring a dark-only high-contrast developer theme, strict sequential test judging (stop on first failure), per-test time/memory/code-length enforcement, and built-in **English (default) & Norwegian (`EN` / `NO`)** language switching.

**Author & Copyright Holder:** Robert Larsen  
**License:** [MIT License](LICENSE.txt)

---

## Screenshots

### Problems Browser (English)
Search and filter across all 60 compression problems by difficulty, category, source, status, or available text language — with clear **green for solved** and **red for attempted/failed** visual feedback.

![LocalJudge Problems View (English)](docs/screenshots/problems_en.png)

### Workspace & Sequential Judging (with Multi-Run Timing Statistics)
Split-pane problem statement and code editor (Rust, Python, C++, C) with real-time sequential execution that stops immediately on the first failing test, configurable multi-run benchmarking (`1×`–`10×` runs per test), per-test `N× runs` badges, and full timing statistics (**Median**, **Mean**, **StdDev σ**, **Min/Max**, **Spread Δ**, **p95**, **IQR**, **CV%**, visual range bars, and all individual run timings).

![LocalJudge Workspace & Test Results](docs/screenshots/workspace_en.png)

### Edit Problems & Multi-Language Support
Edit any existing problem's limits, metadata, or translations independently. Problems can exist in **English**, **Norwegian**, or **both** — single-language problems automatically fall back to the available text with a clear language notice.

![LocalJudge Edit Problem View](docs/screenshots/edit_en.png)

### Built-in Help & JSON Format Guide
Complete reference inside the app for importing problems and test cases via JSON (`.json`), `.in`/`.out`/`.ans` pairs, or `.zip` archives, with one-click copy and saveable template files.

![LocalJudge Help & JSON Format](docs/screenshots/help_en.png)

### Full Norwegian Variant (`NO`)
Switch instantaneously between **English** and **Norwegian** from the top bar — including all UI strings, judge messages, help documentation, and all 60 built-in compression problems.

![LocalJudge Norwegian View](docs/screenshots/problems_no.png)

---

## Features

- **100% Pure Native Rust Desktop App (Zero HTML):** Built with `eframe`/`egui` + `rfd` native Windows dialogs, dark mode only, high-contrast colors, and Windows-native fonts (`Segoe UI` + `Cascadia Mono`).
- **Sequential Judging with Stop-on-First-Failure:**
  - Enforces **max source code length** (bytes) before compilation (`CLE`).
  - Compiles & runs **Rust**, **Python 3**, **C++ 20**, and **C 17** (`CE` on compile failure).
  - Runs tests strictly sequentially (`#1, #2, #3, ...`) and **immediately stops** remaining tests (`SKIPPED`) on the first failure (`WA`, `TLE`, `MLE`, `RE`).
  - Enforces per-test **time limits** (ms) and per-test **memory limits** (MB via Windows Job Objects).
  - **Multi-run Timing Statistics (`1×`–`10×` runs/test, default `3×`):** Runs each passing test multiple times with microsecond precision to report **Median**, **Mean**, **StdDev (σ)**, **Min/Max**, **Spread (Δ)**, **p95**, **IQR**, **CV%** stability rating, a visual range bar, and every individual run's execution time — clearly badged (`3× runs` / `5× runs`) on every test.
- **60 AI-Generated Compression Problems (960 Verified Tests):**
  - **20 Easy**, **20 Medium**, and **20 Hard** compression challenges (RLE, Delta, ZigZag, Varint, Huffman, LZ77/LZSS/LZW, BWT, MTF, Arithmetic Coding, rANS, Wavelet/PNG filters, Optimal Parsing, and more) with motivating stories.
  - All 60 built-in problems are clearly marked as **AI-generated** and cross-verified against reference solutions in Rust, with 16 tests per problem (960 tests total) and full **English + Norwegian** text.
- **Create, Edit, Import & Export Problems and Tests:**
  - Upload problems via form or `.json` file (single object or array, with optional `"language"` and `"translations"`).
  - Edit any existing problem or individual test case, or export a problem (with all translations & tests) as JSON.
  - Bulk-upload tests from matching `.in`/`.out`/`.ans` pairs, `.zip` archives, or `.json` files.
- **Search & Progress Overview:** Track solved, attempted, and unattempted problems across difficulties and categories.

---

## Installation (Windows MSI)

Download and run the standalone Windows installer included in this repository:

- **[`installer/LocalJudge-Setup-1.3.0.msi`](installer/LocalJudge-Setup-1.3.0.msi)** (x64, installs to `Program Files\LocalJudge` with Start Menu and Desktop shortcuts).

When installed in `Program Files`, LocalJudge automatically stores your SQLite database (`local_judge.db`), code drafts (`drafts.json`), language settings (`settings.json`), and sandbox runs in `%LOCALAPPDATA%\LocalJudge\data`.

---

## Building from Source

### Prerequisites
- Rust toolchain (`rustc` / `cargo`, Windows GNU/MinGW with `windres` for embedding the Windows icon & version metadata)
- Optional language runtimes for judging submissions: `rustc`, `python`, `g++`, `gcc`
- Optional for rebuilding the `.msi` installer: [WiX Toolset v4](https://wixtoolset.org/) (`dotnet tool install --global wix`)

### Commands

```powershell
# Run LocalJudge (portable / dev mode, stores data in ./data/)
.\start.ps1

# Start directly in English or Norwegian (or switch anytime via EN / NO in the top bar)
.\target\release\local-judge.exe --lang en
.\target\release\local-judge.exe --lang no

# Build release binary
cargo build --release --bin local-judge

# Run end-to-end judge, translation, and JSON import/export tests
cargo test --release --test e2e_judge

# Rebuild Windows MSI installer
.\installer\build_installer.ps1
```

---

## License

Copyright (c) 2026 **Robert Larsen**.  
Licensed under the **MIT License** — see [`LICENSE.txt`](LICENSE.txt) for details.
