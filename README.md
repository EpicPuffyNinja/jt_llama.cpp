# jt_llama.cpp

Personal fork of [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (which itself forks [llama.cpp](https://github.com/ggerganov/llama.cpp)).

Mostly a sandbox for trying out random ideas to squeeze big MoE models onto a single consumer GPU (16 GB VRAM + system RAM + NVMe) without melting the power bill.

**Fair warning:** this repo is just me experimenting. Nothing here is battle-tested across random hardware, OSes, or models — it's only really proven on my own Linux/CUDA builds so far :D Expect rough edges, way too many env vars, and things that are off by default until you turn them on.

## What's hacked in here right now

- **3-tier MoE expert cache (VRAM / pinned RAM / NVMe):** raw Linux `io_uring` `O_DIRECT` reader (no `liburing` dep), optional contiguous `.epack` sidecar, pinned RAM layer partitioning, lookahead prefetching, and rank/miss gating.
- **Streaming batched prefill:** reuses the existing VRAM cache banks as double-buffered streaming slots with a pinned bounce ring, contiguous GGUF slab reads, and optional dual-drive striping.
- **Grouped MoE MMVQ CUDA kernel:** groups active experts on-GPU for small verify/decode batches (`T=2..16`) so each unique expert is loaded/dequantized once, plus `-1` sentinel early-exit zero-skip.
- **DeltaNet in-VRAM replay rollback:** saves `S_0` + packed inputs on GPU instead of full per-step checkpoint rings (with a pinned-host ring fallback).
- **DFlash tweaks:** NEOX RoPE fix, optional `q8_0`/`q4_0` + sliding-window cross-KV, disk KV session save/load, adaptive draft width, and an experimental NVMe sparse KV pager.
- **NVML DVFS hook:** loads `libnvidia-ml.so.1` via `dlopen` to clamp SM clock ceilings per phase (never touches mem clocks; needs `CAP_SYS_ADMIN` / `sudo`, silently disables itself otherwise).

## Building (Linux + CUDA)

Same CMake flow as `ik_llama.cpp`. CPU/Windows/ROCm/Metal are untested on the new stuff (the `io_uring` reader falls back to `pread`, NVML DVFS is Linux-only).

```bash
git clone https://github.com/EpicPuffyNinja/jt_llama.cpp
cd jt_llama.cpp
cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=ON
cmake --build build --config Release -j$(nproc)
```

Binaries keep the standard `llama-*` names (`build/bin/llama-cli`, `llama-server`, `llama-bench`, `llama-spec-bench`, `llama-perplexity`).

## Env vars

Almost everything new is gated behind `JT_*` env vars so stock behavior stays intact when they're unset. A few of the main ones:

- `JT_AUTO=1` — auto lookahead prefetch + cache-aware gating
- `JT_NVME_TIER=1` / `JT_NVME_RAM_MIB=...` / `JT_NVME_EPACK=...` / `JT_NVME_PIN_LAYERS=...` — 3-tier NVMe + pinned RAM MoE cache
- `JT_PREFILL_STREAM=1` / `JT_PREFILL_GGUF_SLAB=1` / `JT_NVME_STRIPE_FILE=...` — streaming layer prefill (and optional 2nd-drive striping)
- `JT_MOE_GROUPED=1` / `JT_ZERO_SKIP=1` — grouped MoE MMVQ + sentinel early-exit
- `JT_DELTANET_REPLAY=1|2` — in-VRAM DeltaNet rollback (`1`=OOM fallback, `2`=always)
- `JT_DFLASH_KV_TYPE=q8_0` / `JT_DFLASH_CROSS_CTX=4096` / `JT_DFLASH_ADAPT=1` — DFlash KV compression & adaptive draft width
- `JT_DVFS=1` / `JT_DVFS_VRAM_CAP_MHZ=...` / `JT_DVFS_OFFLOAD_CAP_MHZ=...` / `JT_DVFS_PREFILL_CAP_MHZ=...` — ceiling-only NVML SM caps

There are more — honestly just `git grep JT_ src/ common/ ggml/` if you want the full rabbit hole.

## Helper scripts

- [`scripts/jt-epack.py`](scripts/jt-epack.py) — repacks MoE expert tensors from GGUF shard(s) into a single contiguous `JTEPK001` `.epack` sidecar for 1-SQE `io_uring` decode (`--dry-run` to inspect sizes first).
- [`scripts/jt-stripe.py`](scripts/jt-stripe.py) — stages tail `1 MiB` GGUF slabs onto a second drive (`JTSTRP01`) for dual-drive prefill striping.
- [`scripts/jt-dvfsd.py`](scripts/jt-dvfsd.py) + [`scripts/install-jt-dvfsd.sh`](scripts/install-jt-dvfsd.sh) — optional background systemd GPU DVFS daemon supporting both AMD `amdgpu` sysfs and NVIDIA `nvidia-smi` (`sudo bash scripts/install-jt-dvfsd.sh`).

## Upstream & License

All the heavy lifting (model architectures, `IQK` quants, FlashAttention, `DFlash`, server, etc.) comes from [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) and [llama.cpp](https://github.com/ggerganov/llama.cpp). Check [`docs/`](docs/) or upstream's README for model support, quant types, and standard CLI flags.

MIT License — same as upstream (see [`LICENSE`](LICENSE)).
