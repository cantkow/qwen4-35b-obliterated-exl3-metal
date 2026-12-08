# Qwen4-35B-A3B-OBLITERATED EXL3 4bpw (`mul1`) + DFlash2 / MTP + Vision on Apple Silicon (Metal 4 NAX)

Native Apple Silicon Metal 4 NAX serving recipe for **[OBLITERATUS/Qwen4-35B-A3B-OBLITERATED](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)** (derived from `Qwen/Qwen4-35B-A3B`) quantized to **EXL3 4.00 bpw (`mul1` codebook, 250 x 2048 Hessian calibrated)** ([BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-OBLITERATED-EXL3-4bpw) @ `3781b6c575f2`) running in **TensorFold** (`BobClawblaw/TensorFold` branch `feat/qwen4-metal4-unified` @ `52df8ca5e2`) on macOS arm64 (64 GB+ unified memory recommended).

- **Verified `recipe-harness` gate on Apple M5 Ultra (`52df8ca5e2`):** **10/10** logic (thinking on, **226.5 tok/s**, peak **336.3**), **9/10** logic (thinking off, **208.6 tok/s**, peak **266.1**, matching RTX 5090 CUDA's 9/10 on `adversarial-pigeonhole`), **6/6** vision (**109.3 tok/s**), **18/18** structured (`12/12` drafted == plain, bad regex -> HTTP 400), **5/5** tools, and **4/4 exact** speculative parity (**171.2** vs **106.9 tok/s**, **1.60x**, peak **231.8 tok/s** on structured).
- **5,196 tok/s live HTTP Metal 4 NAX prefill:** 2048-row zero-VRAM-state prefill chunking + Metal 4 NAX BF16 GEMM + fused HC `down+inject` + 64-row grouped EXL3 MoE NAX (`p64`, `BK=32` + 4-SG rotations) + GDN-v3 chunkwise WY parallel Gated DeltaNet (`C=64`) + dense and GQA-8 sparse NAX FlashAttention QSA (`52df8ca5e2`) achieve **5,196 tok/s** uncached live HTTP prefill at **9,919 tokens** (`1.906 s` TTFT) and **5,043 tok/s** uncached at **19,808 tokens** (`2.370 s` TTFT, `8,302.8 tok/s` effective wall with prefix cache) while loading the full model + vision tower + DFlash2 in **26.0 s**.
- **Built-in lossless BF16 MTP + external DFlash2:** Alongside the default **`DRAFTER=radixark`** (`RadixArk/Qwen4-35B-A3B-Dflash2`) and optional **`DRAFTER=blackfrost`** (`Blackfrost-AI/Cyber-Frost-35B-DFlash2`), the checkpoint bundles a transplanted lossless BF16 **`mtp-bf16.safetensors`** head (`1.60 GiB` from official `Qwen/Qwen4-35B-A3B`) for zero-extra-download **`DRAFTER=mtp`** serving (**159.5** vs **99.6 tok/s**, **1.60x**, `61.6%` accept, **exact greedy parity**). Speculative rejection sampling guarantees bit-exact target outputs from `OBLITERATED-EXL3-4bpw` with zero effect on refusal behavior.
- **Verbatim lossless BF16 backbone + vision + official Qwen4 template (`~42.5 GiB` on disk):** All 30,720 routed expert matrices are EXL3 4.00 bpw (`15.3 GiB`, mean layer SQNR **50.38 dB**, cosine similarity **0.999834**); attention, Gated DeltaNet, shared experts, hyper-connections, embeddings, `lm_head`, and the 27-layer vision tower stay verbatim BF16/F32 (`6.1 GiB`), paired with 128-shard host-mmap'd FP8 E4M3 PLE (`19.4 GiB`, `0 GiB` GPU VRAM) and the official Qwen4 `chat_template.jinja`.
- **Full `262,144` BF16 KV context + `--vision` + `--instruct-sampling card`** out of the box (`--parallel 2` default; scales to full native **1M context**, `1,048,576` tokens, with `CONTEXT=1048576 PARALLEL=1`).
- **Automatic native libraries:** `python3 -m mac build` builds `tensorfold-native` (`ReleaseFast`) plus pinned `libtfgrammar.dylib` (`xgrammar v0.2.8` for JSON Schema / regex / tool calling), `libturbojpeg.0.dylib` (`libjpeg-turbo 3.1.4.1`), and `libwebpdecoder.3.dylib` (`libwebp v1.6.0`) directly into `../lib`.

**Live `recipe-harness` receipts:** [Run `20261208-163903-logic`](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-m5/20261208-163903-logic/) | [10-Question Logic Gate](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/) | [Ledger Markdown](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-obliterated-exl3-m5.md) | [Ledger JSON](https://github.com/BobClawblaw/recipe-harness/blob/main/stats/qwen4-35b-obliterated-exl3-m5.json)

---

## Quality vs OBLITERATED BF16 Weights

### 1. WikiText-2 Test Evaluation (`100 x 2048 = 204,800` Tokens)

Evaluated directly against full BF16 `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`:

| Metric | Original OBLITERATED BF16 | EXL3 4.00 bpw + FP8 PLE | Delta |
| --- | ---: | ---: | ---: |
| **WikiText-2 Perplexity** | **7.6106** | **7.6192** | **+0.0087 (+0.11%)** |
| **Ground-Truth in Top-1 / Top-5** | 56.38% / 79.34% | 56.33% / 79.32% | -0.05 pp / -0.02 pp |
| **Greedy Top-1 Agreement** | 100.00% | **92.03%** exact match | - |
| **Mean KL `KL(EXL3 \|\| BF16)`** | 0.0000 | **0.0398** (median **0.0132**, high-conf `>=0.95` median **0.00030**) | - |

### 2. Layer-by-Layer Calibration Fidelity (`250 x 2048` Hessians)

All 40 transformer layers (`30,720` routed expert matrices) quantized with **ExLlamaV3 1.7.0** to **4.00 bpw (`mul1` codebook)** using 250 x 2048 Hessian calibration:

- **Routed expert layer SQNR (40 layers):** mean **50.38 dB** (range `42.22-75.59 dB`), cosine similarity **0.999834**.
- **Untouched verbatim BF16/F32 tensors (`6.1 GiB`):** all 1,227 non-expert tensors (Gated DeltaNet, QSA attention, hyper-connections, shared experts, embeddings, `lm_head`, 27-layer vision tower).

---

## Verified `recipe-harness` Gate (`20261208-163903-logic`, Metal 4 NAX + `--vision` + OTF Q8 RadixArk DFlash2)

Served on 1x Apple M5 Ultra (macOS arm64, unified memory), `engine_commit = 52df8ca5e2`, `drafter = radixark` (`RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b218715`), `context = 65536`, `--vision`:

### 10-Question Logic Gate (`9/10` Off + `10/10` On)

- **Thinking Off** (`max_tokens=4096`): **9/10 (90.0%)** | **208.6 tok/s** (peak **266.1**) | 4,821 tokens | 23.1 s total | 0 cut
- **Thinking On** (`max_tokens=50176`): **10/10 (100.0%) - PASS** | **226.5 tok/s** (peak **336.3**) | 5,687 tokens | 6,400 reasoning chars | 25.1 s total | 0 cut | 0 `<think>` leaks

| # | Question | Dimension | Want | Thinking Off | Thinking On | Trace |
|---:|---|---|---:|---|---|---|
| 1 | `river-capacity` | Premise faithfulness | `3` | **PASS** (`3`, 163.6 tok/s, 2.54s) | **PASS** (`3`, 171.7 tok/s, 3.12s, 636c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/river-capacity/) |
| 2 | `syllogism` | Formal syllogistic logic | `C` | **PASS** (`C`, 171.1 tok/s, 2.82s) | **PASS** (`C`, 170.6 tok/s, 3.04s, 452c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential deduction | `Bob` | **PASS** (`Bob`, 170.1 tok/s, 2.15s) | **PASS** (`Bob`, 220.0 tok/s, 3.17s, 934c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction | `Delta` | **PASS** (`Delta`, 213.6 tok/s, 1.66s) | **PASS** (`Delta`, 216.7 tok/s, 2.04s, 470c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Base-rate Bayes | `25` | **PASS** (`25`, 257.5 tok/s, 2.07s) | **PASS** (`25`, 256.4 tok/s, 1.40s, 178c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential mutation | `23` | **PASS** (`23`, 236.2 tok/s, 1.45s) | **PASS** (`23`, 336.3 tok/s, 1.80s, 462c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/state-tracking/) |
| 7 | `code-trace` | Control-flow simulation | `68` | **PASS** (`68`, 266.1 tok/s, 1.38s) | **PASS** (`68`, 283.5 tok/s, 2.53s, 475c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Worst-case combinatorics | `21` | **FAIL** (`9`, 187.8 tok/s, 3.91s) | **PASS** (`21`, 199.2 tok/s, 3.99s, 1,419c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (CRT) | `58` | **PASS** (`58`, 261.4 tok/s, 3.50s) | **PASS** (`58`, 298.8 tok/s, 2.29s, 457c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/modular-crt/) |
| 10 | `dedup-invariant` | Ratio invariant | `100` | **PASS** (`100`, 190.1 tok/s, 1.62s) | **PASS** (`100`, 192.7 tok/s, 1.74s, 917c) | [Trace](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-obliterated-exl3-m5/dedup-invariant/) |

### Speculative Decoding (`RadixArk DFlash2 OTF Q8` vs Undrafted)

**171.2 tok/s** drafted vs **106.9 tok/s** undrafted (**1.60x** speedup) | **4/4 EXACT** greedy parity | **3.00 tok/round**, 35% accepted (`17.54 ms/round`):

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
| --- | ---: | ---: | ---: | ---: | --- |
| `prose` | 120.8 | 107.1 | **1.13x** | 0.05 s | **EXACT** (`10e18b462ea6`) |
| `code` | 167.3 | 106.8 | **1.57x** | 0.21 s | **EXACT** (`aee5d0d1720e`) |
| `structured` | **231.8** | 106.9 | **2.17x** | 0.22 s | **EXACT** (`a64f3d1674bb`) |
| `list` | 164.9 | 106.9 | **1.54x** | 0.21 s | **EXACT** (`c50c61c7ad03`) |

### Standalone Built-in MTP (`DRAFTER=mtp`, Zero Extra Download) & Live HTTP Prefill

- **Standalone `DRAFTER=mtp` (`mtp-bf16.safetensors`):** **159.5 tok/s** drafted vs **99.6 tok/s** plain (**1.60x**), `94` rounds, `162/263` (**61.6%** accept), **2.72 tok/round**, **EXACT** greedy parity.
- **Live HTTP Metal 4 NAX Prefill (`52df8ca5e2`):** **5,196 tok/s** uncached at `9,919` tokens (`1.906 s` TTFT, `5,132.4 tok/s` wall); **5,043 tok/s** uncached at `19,808` tokens (`7,856` cached, `2.370 s` TTFT, `8,302.8 tok/s` effective wall).

### Built-in Vision (`6/6`, `109.3 tok/s`, `3.2 s` total) & Structured / Tools

- **Vision:** **6/6 (100.0%)**: `color-shape` (`red circle`, 49.5 tok/s), `ocr-code` (`CODE-4829`, 32.4 tok/s), `object-count` (`5`, 120.7 tok/s), `spatial-layout` (`triangle`, 136.5 tok/s), `multi-image-compare` (`164`, 133.7 tok/s), `chart-bar-max` (`B`, 112.4 tok/s).
- **Structured Output:** **18/18 obey**, **12/12** drafted == plain, bad regex -> HTTP 400.
- **Tool Calling:** **5/5** tool cases right.

### Comparison Across Qwen4-35B-A3B EXL3 Recipes (`recipe-harness`)

| Target (Metal 4 NAX on M5 Ultra / CUDA on RTX 5090, `--vision` + DFlash2) | Logic Off | Logic On | Vision | Speculative (Drafted vs Plain) | Dashboard |
| --- | ---: | ---: | ---: | --- | --- |
| **This recipe: `Qwen4-35B-OBLITERATED EXL3 4bpw` (M5 Ultra)** | 9/10 (**`208.6 t/s`**) | **10/10** (**`226.5 t/s`**) | **6/6** (**`109.3 t/s`**) | **171.2** vs 106.9 (**1.60x**, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-m5/20261208-163903-logic/) |
| [OBLITERATED 8bpw (M5 Ultra)](https://github.com/BobClawblaw/qwen4-35b-obliterated-exl3-8bpw-metal) | 9/10 (`108.4 t/s`) | **10/10** (`118.5 t/s`) | **6/6** (`80.5 t/s`) | 217.7 vs 107.3 (`2.03x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-8bpw-m5/20261207-151337-logic/) |
| [Base 4bpw v2 (M5 Ultra)](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-metal) | **10/10** (`125.2 t/s`) | **10/10** (`135.7 t/s`) | **6/6** (`76.0 t/s`) | 216.7 vs 116.2 (`1.86x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-m5/20261208-083844-logic/) |
| [Base 8bpw (M5 Ultra)](https://github.com/BobClawblaw/qwen4-35b-a3b-exl3-8bpw-metal) | 9/10 (`94.1 t/s`) | **10/10** (`106.9 t/s`) | **6/6** (`64.5 t/s`) | 177.8 vs 108.2 (`1.64x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-a3b-exl3-8bpw-m5/20261207-151124-logic/) |
| [Sibling CUDA: OBLITERATED 4bpw (1x RTX 5090)](https://github.com/BobClawblaw/qwen4-35b-obliterated-exl3-5090) | 9/10 (`383.3 t/s`) | **10/10** (`382.9 t/s`) | **6/6** (`234.6 t/s`) | 296.7 vs 153.2 (`1.94x`, 4/4 exact) | [Report](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-obliterated-exl3-5090/20261206-230532-logic/) |

---

## Quickstart

### Prerequisites
- Apple Silicon Mac (macOS arm64) with 64 GB+ unified memory recommended (96 GB+ for comfortable multi-stream 256K context + prompt cache; set `MIN_RAM_GIB=0 CONTEXT=65536` to override)
- Xcode Command Line Tools (`clang`, `git`), `cmake`, Zig `0.17.0` (matches `.zig-version` in TensorFold), and Python 3.11+ with `huggingface_hub` (`pip install -U huggingface_hub`)

### Run
```bash
git clone https://github.com/BobClawblaw/qwen4-35b-obliterated-exl3-metal.git
cd qwen4-35b-obliterated-exl3-metal

# Validate resolved settings and serve command (no downloads or GPU access)
python3 -m mac validate

# Download pinned HF checkpoint + DFlash2 drafter, build TensorFold Metal + xgrammar + vision codecs, and start
python3 -m mac up

# Check health and host memory
python3 -m mac status

# Send a test prompt
python3 -m mac chat "Explain how speculative decoding guarantees identical output distributions."

# Tail server logs or stop
python3 -m mac logs -n 50
python3 -m mac down
```

---

## Selecting a Speculative Drafter

The recipe defaults to **`DRAFTER=radixark`** (`RadixArk/Qwen4-35B-A3B-Dflash2`), and supports switching per invocation via environment variable or persistently in `local.toml`:

| `DRAFTER` value | Drafter used | Extra download | Notes |
| --- | --- | ---: | --- |
| `radixark` (default, alias `dflash2`) | `RadixArk/Qwen4-35B-A3B-Dflash2` | ~754 MiB | General-purpose block-8 DFlash2 drafter (OTF Q8 on Metal) |
| `blackfrost` (alias `cyber`) | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` | ~754 MiB | Cyber / security specialized DFlash2 drafter |
| `mtp` | Built-in lossless BF16 MTP head | 0 B | Zero extra download; uses checkpoint's bundled `mtp-bf16.safetensors` |
| `none` (or `PROFILE=reference`) | Undrafted (`--no-drafts`) | 0 B | Plain target decode reference |

Examples:
```bash
# Built-in lossless BF16 MTP head (zero extra download)
DRAFTER=mtp python3 -m mac up

# Cyber-specialized DFlash2 drafter
DRAFTER=blackfrost python3 -m mac up

# Full native 1M context (1,048,576 tokens) with vision on 96 GB+ Macs (~24.3 GiB KV/stream)
CONTEXT=1048576 PARALLEL=1 PROMPT_CACHE_GIB=16 python3 -m mac up

# Plain target decode without speculative drafting
DRAFTER=none python3 -m mac up

# Text-only, 1 stream, lower prompt cache for 64 GB Macs
VISION=false PARALLEL=1 PROMPT_CACHE_GIB=2 python3 -m mac up
```

---

## Configuration & Background Service

Copy `local.example.toml` to `local.toml` (gitignored) to override defaults for your Mac, or pass any setting as an upper-case environment variable (`PORT`, `HOST`, `CONTEXT`, `PARALLEL`, `DRAFTER`, `VISION`, `THINKING`, `INSTRUCT_SAMPLING`, `PROMPT_CACHE_GIB`, `MODEL_DIR`, `DRAFTER_DIR`, `BINARY`, `LIB_DIR`, `MIN_RAM_GIB`).

To generate a macOS `launchd` LaunchAgent plist under `tf_cache` (without auto-loading it):
```bash
python3 -m mac launchd --host 127.0.0.1 --port 30000
```

## License

Recipe scripts, tests, and documentation are licensed under the MIT License (`LICENSE`). TensorFold is licensed under Apache License 2.0 (`LICENSES/Apache-2.0.txt`). See `NOTICE` for full upstream model and drafter attributions.
