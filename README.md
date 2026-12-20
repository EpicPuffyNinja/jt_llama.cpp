# jt_llama.cpp

Personal fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (which itself forks [llama.cpp](https://github.com/ggerganov/llama.cpp)).

Mostly a sandbox for trying out ideas to run big MoE models (`30B` up to `1T`) on a single consumer GPU (`16 GB` RTX 5070 Ti or `24 GB` RX 7900 XTX + system RAM + NVMe) without pulling 300W all day.

**Fair warning:** this repo is experimental. Almost everything new is hidden behind `JT_*` env vars so stock `ik_llama.cpp` stays intact when they're unset. Numbers below come from my own Linux rigs (RTX 5070 Ti 16 GB + 64 GB DDR4 + two NVMe drives, and RX 7900 XTX 24 GB + 32 GB DDR5) with separate prefill/decode timing and live GPU/CPU watt logging.

## Benchmarks

| Model | GPU | Prefill (`pp`, exact) | Decode (`tg`) | Power (DVFS) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3-30B-A3B** (`Q2` / `Q4`, 11-16G) | 5070 Ti / 7900 XTX | VRAM | `183.7` / `143.9 t/s` | `184 @ 101W` / `115 @ 162W` | `Eval20 19/20` |
| **Qwen3-Next-80B** (`UD-Q2_K_XL`, 28G) | 5070 Ti / 7900 XTX | `710 t/s` (AMD 4K) | `198.6` / `107.4 t/s` | `160 @ 74W` / `89 @ 129W` | Also runs in `6.6 GiB` VRAM (`136.5 t/s`) |
| **GLM-4.5-Air-106B** (`IQ1_KT`, 36G) | 5070 Ti | `273.2 t/s` | `76.8 t/s` | `60 @ 101W` / `40 @ 84W` | Native VRAM `blk.46` MTP + lookahead |
| **Qwen3.5-122B** (`UD-IQ2_XXS`, 34G) | 5070 Ti / 7900 XTX | `779.6` / `518.4 t/s` | `85.4` / `70.8 t/s` | `60 @ 91W` / `55 @ 147W` | `Eval20 18-19/20` |
| **MiniMax-M2.7-229B** (`IQ1_S`, 43G) | 5070 Ti | RAM tier | `63.8 t/s` (`47.3` exact) | `56 @ 82W` | `1.56 bpw` loops if you prune experts; keep exact |
| **Qwen3.5-397B** Fast (`UD-IQ2_XXS`, 107G) | 5070 Ti / 7900 XTX | `444.4` / `184.8 t/s` | `196.6` / `50.3 t/s` | pp `385 @ 113W` · tg `139 @ 86W` | `HE-164 88.4%`, `GSM8K-100 96.7%`, `128K` context (`0.16s` disk KV reload, `2.3G` free VRAM mode) |
| **Qwen3.5-397B** Olympiad (`24K-48K`) | 5070 Ti / 7900 XTX | `9.8 GB/s` dual-NVMe | `27.6` / `64.6 t/s` (Lazy-Exact) | `28 @ 78W` / `65 @ 144W` | `AIME 2026` `87.8%` (`maj@3 93.3%`, 0 loops), `HMMT Feb 2026` `57.6%`; `7.8×` faster & `10.9×` less SSD reads/tok than `Magnitude 0.3.40` |
| **Kimi-K2.5 1.026T** Exact (`UD-IQ2_XXS`, 304G) | 5070 Ti | `210.6 t/s` (8.8K) · `156.9` (32K) · `103.9` (64K) | `1.73 t/s` (`+45%` vs GGUF) | pp `132 @ 108W` · tg `1.70 @ 44W` | `32K-64K` MLA (`1.6G` free @ 64K, `0.23-0.47s` disk KV reload), `1.94×` fused 3D MLA MMVQ (`70.6→36.5 ms`) |
| **Kimi-K2.5 1.026T** Cache-biased *(degraded)* | 5070 Ti | n/a | `111.0 t/s` (`98.5%` VRAM hit) | `242W` | Compute/cache ceiling test only; accuracy breaks (`0/4-2/4` loops) since `38 GiB` RAM only pins `5/60` layers |

## Notes from testing

- **Cap the SM clock ceiling, don't lock memory clocks:** Capping only the upper GPU clock (`1800-2100 MHz` on NVIDIA, multi-state `pp_dpm_sclk` masks on AMD) lets the card drop to idle during CPU/NVMe waits and cuts watts `~35-45%` with barely any slowdown on offloaded runs.
- **Dual-NVMe striping:** Splitting a Gen4 (`7 GB/s`) + Gen3 (`3.4 GB/s`) NVMe pair at `~0.33` ratio hits `9.8-9.9 GB/s` sustained prefill. For decode, least-inflight routing (`mod=0`) cuts NVMe wait `~30%` over static modulo.
- **Pruning works on coding/GSM8K, not hard math or 1T on 64 GB RAM:** On `397B`, pinning the sensitive layers (`0-1,45-59`) gets `120-197 t/s` on coding/GSM8K, but competition math (`AIME 2026`) breaks unless you switch to blocking `RD=1` (`27.6 t/s`) or `Lazy-Exact` replay (`64.6 t/s` on 7900 XTX). On `1.026T` with 64 GB RAM you can only pin `5/60` layers, so `RD=1` pruning degrades quality; stick to lossless streaming unless you have way more host RAM.
- **Things that didn't pan out (left off):** SVD/RLS expert approximations, hard layer skipping, running experts on idle CPU DDR4, `SQPOLL`/`IOPOLL` on OpenZFS, Quest NVMe KV paging (`<=128K`), and un-gated `RD=8` DFlash on 384-expert 1T (`0.78×` slower than `T=1` due to cold read blowup).

## New Features

- **3-tier MoE expert cache (VRAM / pinned RAM / dual-NVMe):** raw Linux `io_uring` `O_DIRECT` + `READ_FIXED` reader (no `liburing` dep), `JTEPK001` & mixed-quant `JTEPK002` `.epack` sidecars, dual-NVMe decode striping, pinned RAM layers, and lookahead prefetch.
- **Streaming batched prefill (`JT_PREFILL_STREAM=1`, `JT_PREFILL_TILE_EXPERTS`):** reuses VRAM cache banks as double-buffered streaming slots (`1 MiB` slabs, `C=256` chunking) and supports sub-layer tiling so `4+ GiB` single-layer 1T models still stream bit-exact inside 16 GB VRAM.
- **CUDA & ROCm/HIP kernels:** grouped MoE `MMVQ` (`T=2..16`), `-1` sentinel early-exit, fused 3D multi-column MLA `MMVQ` (`1.94×` faster `T=8` verify), and RDNA3 WMMA / `-real-true16` fixes.
- **Rollback, DFlash, & disk KV:** in-VRAM DeltaNet rollback (`JT_DELTANET_REPLAY=1|2`), `Lazy-Exact` selective expert replay (`JT_LAZY_EXACT=1`), NEOX RoPE + `q8_0`/`q4_0` DFlash cross-KV, deepseek2 DFlash taps, and disk KV session save/load (`JT_KV_SAVE_FILE`/`JT_KV_LOAD_FILE`).
- **DVFS hook (`JT_DVFS=1`):** in-graph NVML (NVIDIA) and `amdgpu` sysfs multi-state ceilings (AMD), plus `jt-dvfsd`.

## Building

```bash
git clone https://github.com/EpicPuffyNinja/jt_llama.cpp
cd jt_llama.cpp

# Linux + NVIDIA CUDA
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89-virtual
cmake --build build --config Release -j$(nproc)

# Linux + AMD ROCm/HIP (RDNA3 gfx1100)
cmake -B build -DGGML_NATIVE=ON -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 -DGGML_HIP_GRAPHS=OFF
cmake --build build --config Release -j$(nproc)
```

Binaries keep the standard `llama-*` names (`build/bin/llama-cli`, `llama-server`, `llama-bench`, `llama-spec-bench`, `llama-perplexity`, `llama-quantize`).

## Env vars

- **NVMe & pinning:** `JT_NVME_TIER=1`, `JT_NVME_RAM_MIB=...`, `JT_NVME_EPACK=...`, `JT_NVME_DECODE_STRIPE_EPACK=...`, `JT_NVME_DECODE_STRIPE_MOD=0`, `JT_NVME_PIN_LAYERS=...`, `JT_UNIFIED_MIXED_QUANT=1`
- **Streaming prefill:** `JT_PREFILL_STREAM=1`, `JT_PREFILL_TILE_EXPERTS=...`, `JT_PREFILL_GGUF_SLAB=1`, `JT_NVME_URING_FIXED=1`, `JT_NVME_STRIPE_FILE=...`, `JT_NVME_STRIPE_RATIO=0.33`
- **Kernels & rollback:** `JT_MOE_GROUPED=1`, `JT_ZERO_SKIP=1`, `JT_DELTANET_REPLAY=1|2`, `JT_LAZY_EXACT=1`
- **DFlash & disk KV:** `JT_DFLASH_KV_TYPE=q8_0|q4_0`, `JT_DFLASH_CROSS_CTX=4096`, `JT_DFLASH_ADAPT=1`, `JT_KV_SAVE_FILE=...`, `JT_KV_LOAD_FILE=...`
- **Auto & DVFS:** `JT_AUTO=1`, `JT_DVFS=1`, `JT_DVFS_VRAM_CAP_MHZ=...`, `JT_DVFS_OFFLOAD_CAP_MHZ=...`, `JT_DVFS_PREFILL_CAP_MHZ=...`

Just `git grep 'JT_' src/ common/ ggml/` if you want the full list.

## Helper scripts

- [`scripts/jt-epack.py`](scripts/jt-epack.py): packs MoE experts from GGUF shard(s) into a contiguous `JTEPK001` or mixed-quant `JTEPK002` `.epack` sidecar (`--dry-run` to inspect first).
- [`scripts/jt-stripe.py`](scripts/jt-stripe.py): stages `1 MiB` GGUF slabs onto a second drive (`--mode tail` or `--mode spread`).
- [`scripts/jt-dvfsd.py`](scripts/jt-dvfsd.py) + [`scripts/install-jt-dvfsd.sh`](scripts/install-jt-dvfsd.sh): optional background systemd GPU DVFS daemon for AMD `amdgpu` sysfs and NVIDIA `nvidia-smi`.

## Upstream & License

All the heavy lifting (model architectures, `IQK` quants, FlashAttention, `DFlash`, server, etc.) comes from [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and [llama.cpp](https://github.com/ggerganov/llama.cpp). Check [`docs/`](docs/) or upstream's README for standard CLI flags.

MIT License (see [`LICENSE`](LICENSE)).
