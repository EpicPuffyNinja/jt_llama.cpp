# jt_llama.cpp

Fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (which forks [llama.cpp](https://github.com/ggerganov/llama.cpp)) focused on **high-throughput, low-power frontier MoE inference (`30B` to `1.026T` parameters) on a single consumer GPU** (`16 GB` NVIDIA / `24 GB` AMD + host RAM + single/dual NVMe).

> **Note:** Most additions are experimental and gated behind opt-in `JT_*` environment variables so stock `ik_llama.cpp` behavior stays intact when unset. Benchmarks below were measured on real hardware with strict phase-isolated `100 ms` NVML/sysfs GPU power, step-wise `100 ms` CPU RAPL (`intel-rapl:0`), zero-swap checks, SHA-256 bit-exact parity verification, and executable / competition-math accuracy suites.

---

## Visual Overview: Input (Prefill), Output (Decode), Energy Efficiency, & Accuracy Frontier

![Input and Output Throughput Across 30B–1.026T Models](docs/assets/model_throughput_overview.svg)

![Long-Context Prefill Scaling and DVFS Energy Efficiency](docs/assets/input_prefill_and_dvfs_efficiency.svg)

![Quality vs Speed Frontier on 397B and 1.026T](docs/assets/accuracy_vs_speed_frontier.svg)

---

## Test Platforms & Measurement Protocol

| Testbed | GPU | CPU & Host RAM | Storage | Backend & DVFS Control |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA 16 GB Rig** | RTX 5070 Ti (`16,303 MiB` usable GDDR7, `sm_120`, 300W TGP) | Ryzen 7 5800X3D (8C/16T), **64 GB DDR4** (`36–38 GiB` zero-swap pinned Tier-2 ceiling) | Gen4 x4 2 TB NVMe (OpenZFS `recordsize=1M`, `7.02 GB/s`) + Gen3 x4 1 TB NVMe (XFS, `3.36 GB/s`; `10.38 GB/s` combined `fio`) | CUDA (`89-virtual`), in-graph NVML (`JT_DVFS=1`) or `jt-dvfsd` |
| **AMD 24 GB Rig** | RX 7900 XTX (`24 GB` GDDR6, `gfx1100`, 305W VBIOS floor) | Ryzen 7 9800X3D (8C/16T AVX-512), **32 GB DDR5** | Gen4 x4 NVMe | ROCm/HIP (`7.1`, Clang 21), in-graph `amdgpu` sysfs multi-state masks (`JT_DVFS=1`) or `jt-dvfsd` |

- **Phase isolation:** Prefill (`pp`) and steady-state decode (`tg`) telemetry are strictly separated (`>= 0.50 s` active decode windows, flushed stdout). Load/idle power is never averaged into active token energy.
- **Honest separation of regimes:** Lossless SHA-256 bit-exact runs, quality-verified accelerated modes (`Eval20`, `HumanEval-164`, `GSM8K-100`, uncontaminated `AIME 2026` & `HMMT Feb 2026`), and degraded roofline probes are explicitly distinguished below.

---

## Cross-Model Outcomes (Single 16 GB RTX 5070 Ti)

| Model & Quant | Disk Size (Active) | Peak VRAM | Best Bit-Exact Input (`pp`) | Best Verified Output (`tg`) | Low-Power DVFS Operating Point | GPU / Sys Tok/J | Verified Quality / Key Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-30B-A3B** (`UD-Q2_K_XL`) | `11.0 GiB` (`3B`) | `~13.8 GiB` | VRAM-resident | **`183.7 t/s`** | `183.7 t/s @ 100.7W` (`2100 MHz`) | **`1.825` / `1.036`** | Full VRAM baseline; ceiling-only DVFS |
| **Qwen3-Next-80B-A3B** (`UD-Q2_K_XL`) | `28.1 GiB` (`3B`) | `15.5 GiB` (`6.6 GiB` 8GB mode) | VRAM/RAM hybrid | **`198.6 t/s`** (Auto) | **`160.2 t/s @ 73.7W`** (`2100 MHz`) / `136.5 @ 83.1W` (`6.6 GiB`) | **`2.172` / `1.156`** | Bit-exact `suf7` (`2.020 T/J`); `6.6 GiB` runs in 8 GB GPU envelope |
| **GLM-4.5-Air-106B** (`IQ1_KT`) | `36.0 GiB` (`12B`) | `14.5 GiB` | **`273.2 t/s`** (`6.63×`) | **`76.8 t/s`** (MTP+LA) | **`60.0 t/s @ 100.8W`** / `39.8 @ 83.8W` (`1800`) | `0.610` / `0.367` | Native VRAM `blk.46` MTP + zero-split copy-stream lookahead |
| **Qwen3.5-122B-A10B** (`UD-IQ2_XXS`) | `34.1 GiB` (`10B`) | `14.8 GiB` | **`779.6 t/s`** (`13.25×`) | **`85.4 t/s`** (Auto) | **`60.2 t/s @ 91W`** (`sar=1`) | **pp `6.826`** / dec `0.663` | `Eval20` `18/20`; `2.43–3.42×` faster than `Magnitude 0.3.33` |
| **MiniMax-M2.7-229B** (`IQ1_S`) | `43.5 GiB` (`10B`) | `14.9 GiB` (`7.6 GiB` 8GB mode) | Tiered RAM | **`63.8 t/s`** (`47.3` bit-exact) | **`55.6 t/s @ 82.0W`** (`33.4 t/s` in `7.6 GiB`) | `0.678` / `0.378` | `1.56 bpw` loops under `RD-Cache` (kept opt-in); bit-exact safe |
| **Qwen3.5-397B-A17B** (`UD-IQ2_XXS`) | `107.0 GiB` (`17B`) | `13.8–15.6 GiB` | **`444.4 t/s`** (`9.77 GB/s`) | **`196.6 t/s`** (Fast) · **`27.6 t/s`** (Deep) · **`10.1 t/s`** (Exact) | pp **`385.3 @ 113.2W`** · Fast **`138.8 @ 86.2W`** · Deep **`27.6 @ 78.2W`** | **pp `3.403/2.115`** · Fast `1.778/1.055` · Deep `0.353/0.196` | `HE-164` `88.4%`, `GSM100` `96.7±2.3%`, `AIME26` `87.8%` (`maj@3 93.3%`), `128K` `18/18` |
| **Kimi-K2.5-1.026T** (`UD-IQ2_XXS`, MLA) | `304.3 GiB` (`32B`) | `14.0–15.5 GiB` | **`210.6 t/s`** (`8.8K`) · **`156.9`** (`32K`) · **`103.9`** (`64K`) | **`1.73 t/s`** (Lossless `T=1`) · `111.0*` (Roofline only) | pp **`131.8 @ 108.2W`** (`4.4K`) · dec **`1.70 @ 44.1W`** (`1800`) | **pp `1.219/0.740`** · dec `0.0386/0.0170` | `32K–64K` `3/3` needles, `0.23–0.47s` disk KV (`1,277×`), `4/4` exact @ `42.6W` (`*111 t/s` degraded) |

---

## Detailed Run Variations

### 1. `Qwen3.5-397B-A17B` (`2.32 bpw`, `107 GiB`) on Single 16 GB RTX 5070 Ti + 64 GB DDR4

#### Prefill, Long Context (`4K → 128K`), Desktop Headroom, & Persistent Disk KV (100% Bit-Exact)

| Run Variation | Context | Input (`pp`) | Output (`tg`) | GPU / CPU W | GPU / Sys T/J | Peak VRAM (Free) | Verification |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Single-NVMe `READ_FIXED` (`5.2K`, Auto / `1800 MHz`) | `5.2K` | `346.6` / `322.8 t/s` | — | `171W` / `102.1W` | `3.161` / `1.902` (`1800`) | `15,662 MiB` | `6.77 GB/s`, SHA bit-exact |
| **Dual-NVMe `r=0.33` (`5.2K`, Auto / `1800 MHz`)** | `5.2K` | **`444.4`** / **`385.3 t/s`** | — | `204.7W` / **`113.2W`** | **`3.403` / `2.115`** (`1800`) | `15,662 MiB` | **`9.67–9.77 GB/s`**, SHA bit-exact |
| Long-Context `32K` Headless / Desktop (`REPLAY=2`) | `32K` | `294.2` / `294.3 t/s` | `51.5` / `52.4 t/s` | `100.5W` (`1800` pp) | `2.747` (`1800` pp) | `15,346` / **`13,938 MiB` (`2.36G` free)** | `18/18` needles, `0` loops |
| Long-Context `64K` Headless / Desktop (`REPLAY=2`) | `64K` | **`396.6`** / `270.2 t/s` | `53.5` / `45.2 t/s` | `120.2W` dec | `0.445` dec | `15,380` / **`13,863 MiB` (`2.44G` free)** | `18/18` needles, `0` loops |
| Long-Context `128K` Headless / Desktop (`REPLAY=2`) | `128K` | **`292.5`** / `156.4 t/s` | `40.8` / `44.1 t/s` | `98.3W` dec | `0.415` dec | `15,492` / **`13,983 MiB` (`2.32G` free)** | `18/18` needles, `0` loops |
| **Persistent Disk KV Resume (`32K` / `64K` / `128K`)** | `32–128K` | **`0.055–0.160 s` TTFT** | `41–53 t/s` | — | **`265–1,089×` faster TTFT** | `28.7 MiB` `DFlash` `Q4_0` KV | 100% SHA-256 bit-exact |

#### Decode Modes: Lossless vs. Fast Mode vs. Uncontaminated Olympiad Deep-Reasoning vs. External Baseline

| Decode Regime & Benchmark | Strict Pass [95% Wilson CI] | Closed / Loops | Output (`tg`) | GPU / CPU W | GPU / Sys T/J | SSD I/O / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Lossless `T=1` `.epack` (`1-NVMe`) | 100% SHA bit-exact | — / `0` | `10.11 t/s` | `58.9W` / `56W` | `0.172` / `0.088` | Beats 84 GB datacenter GPU + Gen5 SSD baseline |
| **Fast Mode — `HumanEval-164` (`df15` Auto / `df11 1800`)** | **`86.6%` (`142/164`) / `88.4%` (`145/164`)** | `0/164` loops | **`196.6` / `138.8 t/s`** | `150.8W` / **`86.2W`** | `1.145` / **`1.559`–`1.778`** | `L0–1,45–59` RAM pinned (`0 ms` SSD wait) |
| **Fast Mode — `GSM8K-100` (3-repeat, `df11 2100/1800`)** | **`96.7 ± 2.3%`** (`290/300` [94.0,98.2]) | `0/300` loops | **`120.9 ± 2.4 t/s`** | **`87.7W` / `62.5W`** | **`1.388` / `0.809`** | `0/1,516` loops across full Fast suite |
| Fast-Mode Control on `MathArena/aime_2026` (`30p`, `24K`) | `1/30` (`3.3%` [0.6,16.7]) | `0/30` / `6` loops | `191.3 t/s` | `104.2W` / `62.3W` | `1.836` / `1.149` | Proves Task-Dependent Expert-Fidelity Boundary |
| **Deep-Reasoning Dual-NVMe — `AIME 2026` (`3-seed`, `90` evals)** | **`87.8 ± 6.9%` · `maj@3 = 28/30 (93.3%)`** | **`79/79` (100%) / `0`** | **`27.62 t/s`** | **`78.2W` / `62.9W`** | **`0.353` / `0.196`** | `seeds {42,123,999}` (`24,28,27/30`), `0` wrong, `98.8 MiB/t`, `0.39 kWh` |
| **Deep-Reasoning `48K` Recovery (`6` truncs, `REPLAY=2`)** | **`4/6` → `28/30` (`93.3%` two-stage)** | `6/6` / `0` loops | `26.53 t/s` | `78.2W` GPU | `0.339` GPU | `15,522 MiB` VRAM (`781 MiB` free at `-c 53248`) |
| **Deep-Reasoning Dual-NVMe — `HMMT Feb 2026` (`33p`, `sympy`)** | **`19/33` (`57.6%` [40.8,72.8])** | **`19/19` boxed / `0`** | **`27.65 t/s`** | **`78.7W` / `66.3W`** | **`0.351` / `0.191`** | `0` loops over `626K` tok, `58.4 TiB` raw NVMe |
| External Baseline: `Magnitude 0.3.40` (`32k`, strat. `6p`, same GGUF) | `5/6` (`83.3%` [43.7,97.0]) | `5/5` (`1` drop) / `0` | `3.53 t/s` | `73.0W` / `77.7W` | `0.0484` / `0.0234` | **`80.97 TiB`** (`1,075 MiB/t`) — **`jt_llama.cpp` is `7.82×` faster, `10.9×` less SSD I/O/tok, `6/6` across all 3 seeds** |

---

### 2. `Kimi-K2.5` (`1.026T`, `304.3 GiB`, MLA `arch=deepseek2`) on Single 16 GB RTX 5070 Ti + 64 GB DDR4

| Variation (`Kimi-K2.5 UD-IQ2_XXS`, `384` exp/layer) | Parity / Quality | Input (`pp`) / Output (`tg`) | GPU / CPU W | GPU / Sys T/J | Peak VRAM / Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Lossless `T=1`: GGUF `1-NVMe` → `.epack 1-NVMe` → **Dual-NVMe `mod=0`** | **100% SHA exact** | `3.28` / `1.19 → 1.36 →` **`1.73 t/s`** | `54.9 → 71.5W` | `0.0242` / `0.0136` | **`+45.4%`** vs GGUF (`d1=35.6%`), `14,942 MiB` |
| **Lossless `T=1`: Dual-NVMe `mod=0` @ `1800 MHz` DVFS** | **100% SHA exact** | `3.21` / **`1.70 t/s`** | **`44.1W` / `55.9W`** | **`0.0386` / `0.0170`** | **`-38.5%` GPU W** (`+59.5%` GPU T/J) |
| **Lossless `RD=8` Quality Ground Truth (`temp=0.6`, `1800 MHz`)** | **`4/4` PASS, `0` loops** | `3.26` / `1.63 t/s` | **`42.6W` / `54.7W`** | `0.0382` / `0.0167` | `362t` crisp stop (`he_01/04`, `gsm_01/02`), `14,776 MiB` |
| Lossless `Kimi-K2.5-DFlash` (`Q4_K_M`, `RD=8`, `1800 MHz`) | `alen=4.70`, exact | `3.07` / `1.34 t/s` | `42.5W` / `59.4W` | `0.0315` / `0.0131` | `0.78×` `T=1`: `8`-tok verify expands unique cold reads `~6.0×` |
| **Tile-Stream Prefill `4.4K` (`tile=128`, 1-NVMe → Dual-33% Auto)** | **SHA exact, `3/3`** | `98.96 →` **`139.15 t/s`** | `196.6W` / `69.3W` | `0.7076` / `0.5233` | **`9.89 GB/s`** (`+40.6%`), `14,442 MiB` |
| **Tile-Stream Prefill `4.4K` (`tile=128`, Dual-33% `1800 MHz`)** | **SHA exact, `3/3`** | **`131.82 t/s`** | **`108.2W` / `69.9W`** | **`1.2188` / `0.7404`** | `+72.2%` GPU T/J, `9.59 GB/s` |
| **Tile-Stream Prefill `8.8K` Single-Pass (`tile=96`, Auto / `1800`)** | **SHA exact, `3/3`** | **`210.55`** / `147.34 t/s` | `279.7W` / `132.1W` | `0.7528` / **`1.1155`** | **`98.8%`** of `265.7 GiB` I/O hidden (`fin_io=0.46 s`) |
| **MLA `32K` (`31,240t`, `tile=96`, `2100 MHz`) + Disk KV Resume** | **`3/3`, `0` loops, SHA exact** | **`156.87 t/s`** → **`0.228 s` (`873×`)** | `162.0W` / `70.2W` | **`0.9683` / `0.6755`** | `15,448 MiB`, `1.11 GiB` `Q8_0` KV, `99.5%` I/O hidden |
| **MLA `64K` (`62,733t`, `tile=64`, `-b 4096`, `2100 MHz`) + Disk KV** | **`3/3`, `0` loops, SHA exact** | **`103.88 t/s`** → **`0.473 s` (`1,277×`)** | **`136.5W` / `69.3W`** | **`0.7609` / `0.5048`** | **`14,658 MiB` (`1.61 GiB` free!)**, `2.23 GiB` `Q8_0` KV |
| **Fused 3D MLA MMVQ (`T=8` verify, `mla=2`, `quantize_q8_1_3d`)** | Numerical parity | `70.6 →` **`36.5 ms/step` (`1.94×`)** | `232.6W` | `1.94×` step speedup | Eliminates `23,424` launches/step, `-418 MiB` VRAM |
| *Pruned `RD=1` (`JT_GATE_RENORM` `0.50/0.85/1.00`, `cm0+lazy`)* | *`1/4–2/4` (loops — rejected)* | *— / `7.06–10.06 t/s`* | *`83.7–91.4W`* | *Degraded* | *Honest negative: fails quality gate* |
| *Physical Decode Roofline (`rb=1.20`, all 60L, `0` NVMe stalls)* | *`0/4` (`4` loops — roofline)* | *— / **`111.02 t/s`*** | *`241.6W`* | *Roofline only* | *`vram_hr=98.5%`, `alen=6.45`, `14,292 MiB` — Capacity–Quality Wall* |

---

### 3. AMD RDNA3 (`RX 7900 XTX 24 GB`, ROCm/HIP `7.1`, `32 GB DDR5`)

| Model & Variation (`gfx1100`, `0` NaNs via `-real-true16` fix) | Quality / Parity | Input (`pp`) / Output (`tg`) | GPU / CPU W | GPU / Sys T/J | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-30B-A3B** (`UD-Q4_K_XL`, `suf6+grp1`, Auto / `ceil_772`) | `Eval20` **`19/20`**, `0` loops | — / `143.9` → **`115.4 t/s`** | `293W` → **`161.8W`** | **`0.713` / `0.609`** (`+45%`) | Multi-state `pp_dpm_sclk` preserves `13.8W` deep idle |
| **Qwen3-Next-80B-A3B** (`UD-Q2_K_XL`, `suf6`, Auto / `JT_DVFS=1`) | `Eval20` **`19/20`**, `2/2` needles | **`710.3`** / `107.4` → **`89.5 t/s`** | `244W` → **`128.7W`** | **`0.695` / `0.513`** (`+55%`) | **`5.51×`** over mainline Vulkan (`19.51 t/s`) |
| **Qwen3.5-122B-A10B** (`UD-IQ2_XXS`, `grp1`, Auto / `ceil_772`) | `Eval20` **`19/20`**, `0` loops | **`518.4`** (`2K`) / `70.8` → **`55.2 t/s`** | `253W` → **`147.3W`** | **pp `3.10`** / dec `0.375` | `3.88×` streaming prefill; `0` swap in 32 GB DDR5 |
| **Qwen3.5-397B** Fast (`L2_44 pin52-59`, `df11`/`df15`) | `Eval20` **`19/20`**, `0` loops | **`184.8`** (`4K`, `37×`) / **`26.0`–`50.3 t/s`** | **`101.1W`** (`df15`) | pp `0.871` / dec `0.384` | Compact `100.3 GiB` `.epack`, `14.5G` VRAM + `16G` RAM |
| **Qwen3.5-397B `Lazy-Exact` MoE (`JT_LAZY_EXACT=1`, `AIME 2026` 10p)** | **`8/10 (80.0%)`**, **`8/8` closed, `0` loops** | — / **`64.59 t/s`** (`107.6` Auto) | **`143.9W` / `40.3W`** | **`0.449` / `0.351`** | **`3.08×`** vs AMD blocking Deep (`20.95`), **`2.44×`** vs RTX 5070 Ti Deep (`26.43`) at matching `80%` (`9.2 Wh/solve`) |

---

## Key Engineering Laws & Honest Failure Boundaries

1. **Ceiling-Only DVFS Law:** Never lock memory clock floors during heterogeneous offload (breaks deep sleep). Clamping only the SM clock ceiling (`1800–2100 MHz` NVIDIA / multi-state `pp_dpm_sclk` masks on AMD) preserves deep idle during CPU/NVMe waits and boosts `GPU Tok/J` by **`+44%` to `+72%`** with `<5%` speed loss on I/O-bound phases.
2. **Asymmetric Dual-NVMe Bandwidth Matching (`r* = B_1 / (B_0 + B_1)`):** Combining a Gen4 x4 NVMe (`7.02 GB/s`) with a Gen3 x4 NVMe (`3.36 GB/s`) peaks at `r ≈ 0.33` (`9.77–9.90 GB/s` sustained prefill = `95.4%` raw `fio`). For sub-layer tiling, Bresenham `--mode spread` keeps every tile balanced; for decode, queue-weighted least-inflight routing (`mod=0`) beats static modulo (`-30%` SSD wait).
3. **Sub-Layer Tile-Streaming Solves the 1T VRAM Wall:** When a single MoE layer (`4.33 GiB` on 1.026T) exceeds half of available VRAM cache, double-buffering `E_tile` experts (`tile=192/128/96/64`) overlaps `98.8%–99.5%` of Dual-NVMe I/O behind `MMQ_ID` compute bit-exact up to `64K` MLA context.
4. **Task-Dependent Expert-Fidelity Boundary (`397B`):** Skipping non-pinned middle-layer misses works reliably for coding (`88.4%` HumanEval) and grade-school math (`96.7%` GSM8K) at `120–197 t/s`, but collapses on Olympiad proofs (`AIME 2026`: `3.3%` Fast vs. `87.8%` / `maj@3 93.3%` blocking `RD=1` Deep or `80.0%` `Lazy-Exact` surgical replay).
5. **1.026T Capacity–Quality Wall on 64 GB DDR4 / 16 GB VRAM:** `36–38 GiB` zero-swap DDR4 pins `17/60` (`28.3%`) layers on 397B vs. only `5/60` (`8.3%`) on 1.026T (`304 GiB`), where `L06–10` (`+349.5%` PPL, `L06` routed norm `858.6%` of input) and `L56–60` (`+179.1%` PPL) form steep cliffs. While fused 3D MLA + anti-thrashing proves `111.0 t/s` physical GPU/cache headroom, `RD=1` pruning degrades 1T quality (`1/4–2/4` vs. `4/4` lossless `RD=8`), making larger host RAM (`128–256 GB`) or lossless streaming the honest path for 1T decode.
6. **Falsified Ideas (Kept Off / Not Shipped):** Cross-expert SVD (`R_eff = 83.5%`), online RLS surrogates (`R^2 <= 0.15`), hard MoE layer bypass, idle-CPU DDR4 expert compute (`151 us` > `126 us` PCIe + `15 us` GPU), `SQPOLL`/`IOPOLL` on OpenZFS, Quest NVMe sparse KV paging for `<=128K` hybrid MoEs (`-80.6%`), and `>=42 GiB` Tier-2 pinned RAM on 64 GB hosts (triggers swap cliff).

---

## Core Systems Features

- **3-Tier MoE Expert Cache (VRAM / Pinned RAM / Dual-NVMe `io_uring`):** Raw Linux `io_uring` `O_DIRECT` + `IORING_REGISTER_BUFFERS`/`FILES` reader (zero `liburing` dependency), `JTEPK001` & mixed-quant `JTEPK002` `.epack` sidecars, queue-weighted dual-NVMe decode striping (`JT_NVME_DECODE_STRIPE_EPACK`), disjoint critical-layer RAM pinning (`JT_NVME_PIN_LAYERS`), lookahead prefetching, and rank/miss gating.
- **Layer- & Sub-Layer Tile-Streaming Prefill (`JT_PREFILL_STREAM=1`, `JT_PREFILL_TILE_EXPERTS`):** Zero-extra-VRAM double-buffered streaming over `1 MiB` contiguous GGUF slabs with recyclable `C=256` chunking and asymmetric dual-NVMe Bresenham spread striping.
- **CUDA & ROCm/HIP Kernel Optimizations:** 64-register grouped MoE `MMVQ` (`JT_MOE_GROUPED=1`, `T=2..16`), `-1` sentinel early-exit (`JT_ZERO_SKIP=1`), **fused 3D multi-column MLA MMVQ (`quantize_q8_1_3d`, `1.94×` faster `T=8` verify)**, and RDNA3 WMMA / `-real-true16` numerical fixes.
- **Speculative Decoding, Rollback, & Long-Context KV:** In-VRAM DeltaNet replay rollback (`JT_DELTANET_REPLAY=1|2`), surprise-triggered surgical `Lazy-Exact` expert replay (`JT_LAZY_EXACT=1`), `DFlash` NEOX RoPE + `q8_0`/`q4_0` sliding-window cross-KV + deepseek2 target-layer taps, and persistent disk KV session save/load (`JT_KV_SAVE_FILE` / `JT_KV_LOAD_FILE`).
- **Ceiling-Only Phase-Aware DVFS (`JT_DVFS=1`):** In-graph NVML (NVIDIA) and `amdgpu` sysfs multi-state masks (AMD), plus standalone `jt-dvfsd` systemd daemon.

---

## Building

### Linux + NVIDIA CUDA
```bash
git clone https://github.com/EpicPuffyNinja/jt_llama.cpp
cd jt_llama.cpp
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-virtual
cmake --build build --config Release -j$(nproc)
```

### Linux + AMD ROCm/HIP (RDNA3 `gfx1100`)
```bash
cmake -B build -DGGML_NATIVE=ON -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DGGML_HIP_GRAPHS=OFF
cmake --build build --config Release -j$(nproc)
```

Binaries keep standard `llama-*` names (`build/bin/llama-cli`, `llama-server`, `llama-bench`, `llama-spec-bench`, `llama-perplexity`, `llama-quantize`).

---

## Key `JT_*` Environment Variables

Everything new is opt-in (unset = stock behavior):

| Category | Key Env Vars | Purpose |
| :--- | :--- | :--- |
| **3-Tier NVMe & Pinning** | `JT_NVME_TIER=1`, `JT_NVME_RAM_MIB`, `JT_NVME_EPACK`, `JT_NVME_DECODE_STRIPE_EPACK`, `JT_NVME_DECODE_STRIPE_MOD=0`, `JT_NVME_PIN_LAYERS`, `JT_UNIFIED_MIXED_QUANT=1` | 3-tier VRAM/RAM/NVMe cache, `JTEPK001`/`JTEPK002` `.epack`, dual-NVMe decode striping, critical-layer RAM pinning |
| **Streaming Prefill** | `JT_PREFILL_STREAM=1`, `JT_PREFILL_TILE_EXPERTS`, `JT_PREFILL_GGUF_SLAB=1`, `JT_NVME_URING_FIXED=1`, `JT_NVME_STRIPE_FILE`, `JT_NVME_STRIPE_RATIO=0.33` | Full-layer & sub-layer double-buffered tile-streaming prefill with `READ_FIXED` dual-drive striping |
| **Kernels & Rollback** | `JT_MOE_GROUPED=1`, `JT_ZERO_SKIP=1`, `JT_DELTANET_REPLAY=1\|2`, `JT_LAZY_EXACT=1` | Grouped MoE `MMVQ`, `-1` early exit, in-VRAM DeltaNet rollback, surprise-triggered exact replay |
| **Speculative & Disk KV** | `JT_DFLASH_KV_TYPE=q8_0\|q4_0`, `JT_DFLASH_CROSS_CTX=4096`, `JT_DFLASH_ADAPT=1`, `JT_KV_SAVE_FILE`, `JT_KV_LOAD_FILE` | Compact `DFlash` cross-KV, adaptive draft width, persistent disk KV session save/resume |
| **Auto & DVFS** | `JT_AUTO=1`, `JT_DVFS=1`, `JT_DVFS_VRAM_CAP_MHZ`, `JT_DVFS_OFFLOAD_CAP_MHZ`, `JT_DVFS_PREFILL_CAP_MHZ` | Adaptive lookahead/gating & ceiling-only per-phase SM frequency caps |
| **Opt-In Experimental** | `JT_DEPTH_RD_SCHEDULE`, `JT_CACHE_ROUTER_BIAS`, `JT_GATE_RENORM`, `JT_BYPASS_LAYERS` | Per-layer rank depth, cache-biased routing, surviving-expert weight renorm, diagnostic layer bypass |

For the full list: `git grep 'JT_' src/ common/ ggml/`.

---

## Helper Scripts

- [`scripts/jt-epack.py`](scripts/jt-epack.py) — Repacks MoE expert tensors from GGUF shard(s) into a single contiguous `JTEPK001` (uniform) or `JTEPK002` (mixed-quant per-layer descriptor) `.epack` sidecar for 1-SQE `io_uring` decode (`--dry-run` to inspect sizes first).
- [`scripts/jt-stripe.py`](scripts/jt-stripe.py) — Stages `1 MiB` GGUF slabs onto a second drive (`JTSTRP01`) for dual-drive prefill striping (`--mode tail` for full-layer streaming, `--mode spread` for Bresenham sub-layer tile balance).
- [`scripts/jt-dvfsd.py`](scripts/jt-dvfsd.py) + [`scripts/install-jt-dvfsd.sh`](scripts/install-jt-dvfsd.sh) — Optional background systemd ceiling-only GPU DVFS daemon for AMD `amdgpu` sysfs and NVIDIA `nvidia-smi`.

---

## Upstream & License

Core inference engine, model architectures, `IQK` quants, FlashAttention, `DFlash`, and server come from [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and [llama.cpp](https://github.com/ggerganov/llama.cpp). See [`docs/`](docs/) for upstream documentation and CLI flags.

Licensed under the **MIT License** — see [`LICENSE`](LICENSE) (includes ggml, llama.cpp, ik_llama.cpp, and jt_llama.cpp authors).
