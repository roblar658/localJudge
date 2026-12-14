# LocalJudge

**LocalJudge** is a 100% pure native Rust desktop competitive programming judge (`egui` / `eframe` — **zero HTML, CSS, JavaScript, or browser**) featuring a dark-only high-contrast developer theme, strict sequential test judging (stop on first failure), per-test time/memory/code-length enforcement, and built-in **English (default) & Norwegian (`EN` / `NO`)** language switching.

**Author & Copyright Holder:** Robert Larsen  
**License:** [MIT License](LICENSE.txt)

---

## Screenshots

### Problems Browser (English)
Search and filter across all 120 built-in problems (60 Compression + 60 Fourier/FFT/Wavelet/DWT) by difficulty, category, source, status, or available text language — with clear **green for solved** and **red for attempted/failed** visual feedback.

![LocalJudge Problems View (English)](docs/screenshots/problems_en.png)

### Workspace & Sequential Judging (with Multi-Run Timing Statistics)
Split-pane problem statement and code editor (Rust, Python 3, Python 3 + NumPy, Java, C++ 20, C 17) with real-time sequential execution that stops immediately on the first failing test, configurable multi-run benchmarking (`1×`–`10×` runs per test), per-test `N× runs` badges, and full timing statistics (**Median**, **Mean**, **StdDev σ**, **Min/Max**, **Spread Δ**, **p95**, **IQR**, **CV%**, visual range bars, and all individual run timings).

![LocalJudge Workspace & Test Results](docs/screenshots/workspace_en.png)

### Fourier, FFT, Wavelet & DWT Challenges
Includes 60 dedicated signal-processing & transform problems (`FE01`–`FE20`, `FM01`–`FM20`, `FH01`–`FH20`) across **Fourier**, **FFT**, **Wavelet**, and **DWT**, each with motivating stories, exact mathematical specifications, and 16 verified tests.

![LocalJudge Fourier/FFT Problem Workspace](docs/screenshots/fourier_en.png)

### Edit Problems & Multi-Language Support
Edit any existing problem's limits, metadata, or translations independently. Problems can exist in **English**, **Norwegian**, or **both** — single-language problems automatically fall back to the available text with a clear language notice.

![LocalJudge Edit Problem View](docs/screenshots/edit_en.png)

### Built-in Help & JSON Format Guide
Complete reference inside the app for importing problems and test cases via JSON (`.json`), `.in`/`.out`/`.ans` pairs, or `.zip` archives, with one-click copy and saveable template files.

![LocalJudge Help & JSON Format](docs/screenshots/help_en.png)

### Full Norwegian Variant (`NO`)
Switch instantaneously between **English** and **Norwegian** from the top bar — including all UI strings, judge messages, help documentation, and all 120 built-in problems.

![LocalJudge Norwegian View](docs/screenshots/problems_no.png)

---

## Features

- **100% Pure Native Rust Desktop App (Zero HTML):** Built with `eframe`/`egui` + `rfd` native Windows dialogs, dark mode only, high-contrast colors, and Windows-native fonts (`Segoe UI` + `Cascadia Mono`).
- **Sequential Judging with Stop-on-First-Failure:**
  - Enforces **max source code length** (bytes) before compilation (`CLE`).
  - Compiles & runs **Rust**, **Python 3**, **Python 3 + NumPy**, **Java**, **C++ 20**, and **C 17** (`CE` on compile/syntax failure).
  - **First-class Python 3 + NumPy & Java support:** Automatically discovers Python + `numpy` (`LOCALJUDGE_PYTHON_NUMPY`, `VIRTUAL_ENV`, `CONDA_PREFIX`, `PATH`, `py -3`) with single-thread BLAS (`OPENBLAS_NUM_THREADS=1`) and discovers Java JDK (`LOCALJUDGE_JAVA_HOME`, `PATH`, `JAVA_HOME`, `~/.jdks`, `Program Files`) with dynamic `-Xmx` + `-XX:+UseSerialGC` and automatic public class name detection (supports `Main` or any custom `public class`), keeping memory well within strict per-test limits.
  - Runs tests strictly sequentially (`#1, #2, #3, ...`) and **immediately stops** remaining tests (`SKIPPED`) on the first failure (`WA`, `TLE`, `MLE`, `RE`).
  - Enforces per-test **time limits** (ms) and per-test **memory limits** (MB via Windows Job Objects).
  - **Multi-run Timing Statistics (`1×`–`10×` runs/test, default `3×`):** Runs each passing test multiple times with microsecond precision to report **Median**, **Mean**, **StdDev (σ)**, **Min/Max**, **Spread (Δ)**, **p95**, **IQR**, **CV%** stability rating, a visual range bar, and every individual run's execution time — clearly badged (`3× runs` / `5× runs`) on every test.
- **120 AI-Generated Problems (1,920 Verified Tests):**
  - **60 Compression Problems** (`E01`–`E20`, `M01`–`M20`, `V01`–`V20` — 20 Easy, 20 Medium, 20 Hard): RLE, Delta, ZigZag, Varint, Huffman, LZ77/LZSS/LZW, BWT, MTF, Arithmetic Coding, rANS, Wavelet/PNG filters, Optimal Parsing, and more.
  - **60 Fourier Transform, FFT, Wavelet & DWT Problems** (`FE01`–`FE20`, `FM01`–`FM20`, `FH01`–`FH20` — 20 Easy, 20 Medium, 20 Hard; 15 each in `Fourier`, `FFT`, `Wavelet`, `DWT`): DFT/Parseval, Goertzel, Hann/STFT, Bandpass, 1D & 8×8 2D DCT-II, Bluestein arbitrary-length FFT, 2D FFT image registration, Cepstrum echo detection, Spectral Deconvolution, NTT (`mod 998244353`), FWHT XOR convolution, Wildcard & Circular DNA FFT matching, Polynomial Inversion, CDQ + NTT, Subset Convolution, Huge Integer Multiplication, Integer Haar S-transform (1D/2D/Mallat/SPIHT), Le Gall 5/3 lifting (1D/2D arbitrary size), Q16 CDF 9/7, Daubechies `db2`/`db3`, À Trous SWT, Morlet CWT scalogram, 1D/2D Wavelet Packet Best-Basis DP, and Rate-Distortion DP.
  - All 120 built-in problems have motivating stories, are clearly marked as **AI-generated**, and are cross-verified against reference solutions in Rust with 16 tests per problem (1,920 tests total) and full **English + Norwegian** text.
- **Create, Edit, Import & Export Problems and Tests:**
  - Upload problems via form or `.json` file (single object or array, with optional `"language"` and `"translations"`).
  - Edit any existing problem or individual test case, or export a problem (with all translations & tests) as JSON.
  - Bulk-upload tests from matching `.in`/`.out`/`.ans` pairs, `.zip` archives, or `.json` files.
- **Search & Progress Overview:** Track solved, attempted, and unattempted problems across difficulties and categories.

---

## Installation (Windows MSI)

Download and run the standalone Windows installer included in this repository:

- **[`installer/LocalJudge-Setup-1.6.0.msi`](installer/LocalJudge-Setup-1.6.0.msi)** (x64, installs to `Program Files\LocalJudge` with Start Menu and Desktop shortcuts).

When installed in `Program Files`, LocalJudge automatically stores your SQLite database (`local_judge.db`), code drafts (`drafts.json`), language settings (`settings.json`), and sandbox runs in `%LOCALAPPDATA%\LocalJudge\data`.

---

## Building from Source

### Prerequisites
- Rust toolchain (`rustc` / `cargo`, Windows GNU/MinGW with `windres` for embedding the Windows icon & version metadata)
- Optional language runtimes for judging submissions: `rustc`, `python` (+ `numpy`), `javac`/`java` (JDK), `g++`, `gcc`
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
