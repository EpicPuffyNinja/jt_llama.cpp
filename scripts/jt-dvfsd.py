#!/usr/bin/env python3
"""
jt-dvfsd — lightweight background GPU DVFS daemon for local LLM inference.

Auto-detects NVIDIA (nvidia-smi) or AMD (amdgpu sysfs):
  - NVIDIA: ceiling-only SM clock caps (`-lgc min,cap`), auto clocks when idle.
  - AMD RDNA3: caps core clock on sustained VRAM-resident decode while leaving
    idle and CPU/RAM-offloaded MoE regimes in `auto` DPM so low-power sleep states
    still engage during host/PCIe waits.

Usage:
  sudo python3 scripts/jt-dvfsd.py
  sudo python3 scripts/jt-dvfsd.py --dry-run
  python3 scripts/jt-dvfsd.py --self-test
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Regime(Enum):
    IDLE = "IDLE"
    OFFLOADED_MOE = "OFFLOADED_MOE"
    VRAM_RESIDENT = "VRAM_RESIDENT"


@dataclass
class Telemetry:
    gpu_util_pct: float
    mem_used_mib: float
    mem_total_mib: float
    power_w: float


@dataclass
class Config:
    gpu_index: int = 0
    poll_interval_s: float = 0.5
    hysteresis_ticks: int = 3          # ~1.5s sustained before switching
    idle_util_pct: float = 8.0
    vram_resident_util_pct: float = 72.0
    min_vram_for_llm_mib: float = 2048.0  # ignore small desktop compositor spikes
    nv_min_mhz: int = 300
    nv_vram_cap_mhz: int = 2100
    nv_offload_cap_mhz: int = 900
    amd_card: str = ""                 # empty = auto-pick largest-VRAM amdgpu card
    amd_sclk_low_idx: str = "1"        # e.g. 500 MHz index on RDNA3
    amd_mclk_idx: str = "3"            # 3 = full mem clock, 2 = lower-power step
    dry_run: bool = False


class RegimeClassifier:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.current: Regime = Regime.IDLE
        self._pending: Optional[Regime] = None
        self._streak: int = 0

    def raw_classify(self, t: Telemetry) -> Regime:
        if t.mem_used_mib < self.cfg.min_vram_for_llm_mib or t.gpu_util_pct < self.cfg.idle_util_pct:
            return Regime.IDLE
        if t.gpu_util_pct >= self.cfg.vram_resident_util_pct:
            return Regime.VRAM_RESIDENT
        return Regime.OFFLOADED_MOE

    def update(self, t: Telemetry) -> Optional[Regime]:
        candidate = self.raw_classify(t)
        if candidate == self.current:
            self._pending = None
            self._streak = 0
            return None

        if candidate == self._pending:
            self._streak += 1
        else:
            self._pending = candidate
            self._streak = 1

        if self._streak >= self.cfg.hysteresis_ticks:
            self.current = candidate
            self._pending = None
            self._streak = 0
            return self.current
        return None


class NvidiaBackend:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    def poll(self) -> Telemetry:
        cmd = [
            "nvidia-smi",
            "-i", str(self.cfg.gpu_index),
            "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True).strip()
        util, used, total, pwr = [float(x.strip()) for x in out.split(",")]
        return Telemetry(util, used, total, pwr)

    def apply(self, regime: Regime) -> str:
        if regime == Regime.IDLE:
            cmd = ["nvidia-smi", "-i", str(self.cfg.gpu_index), "-rgc"]
            desc = "auto (reset SM ceiling)"
        elif regime == Regime.VRAM_RESIDENT:
            cap = f"{self.cfg.nv_min_mhz},{self.cfg.nv_vram_cap_mhz}"
            cmd = ["nvidia-smi", "-i", str(self.cfg.gpu_index), "-lgc", cap]
            desc = f"ceiling-only [{self.cfg.nv_min_mhz}, {self.cfg.nv_vram_cap_mhz}] MHz"
        else:
            cap = f"{self.cfg.nv_min_mhz},{self.cfg.nv_offload_cap_mhz}"
            cmd = ["nvidia-smi", "-i", str(self.cfg.gpu_index), "-lgc", cap]
            desc = f"ceiling-only [{self.cfg.nv_min_mhz}, {self.cfg.nv_offload_cap_mhz}] MHz"

        if not self.cfg.dry_run:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return desc

    def restore(self) -> None:
        if not self.cfg.dry_run:
            subprocess.run(
                ["nvidia-smi", "-i", str(self.cfg.gpu_index), "-rgc"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


class AmdSysfsBackend:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.dev_path = self._find_amd_card(cfg.amd_card)
        self.hwmon_path = self._find_hwmon(self.dev_path)

    @staticmethod
    def _find_amd_card(explicit_card: str) -> str:
        if explicit_card:
            d = f"/sys/class/drm/{explicit_card}/device"
            if os.path.isfile(os.path.join(d, "pp_dpm_sclk")):
                return d
            raise RuntimeError(f"Requested AMD card {explicit_card} has no pp_dpm_sclk at {d}")

        # pick the discrete GPU with the most VRAM so we don't grab a CPU iGPU (card0) by mistake
        best_dev = ""
        best_vram = -1
        for d in sorted(glob.glob("/sys/class/drm/card*/device")):
            busy = os.path.join(d, "gpu_busy_percent")
            sclk = os.path.join(d, "pp_dpm_sclk")
            vram_f = os.path.join(d, "mem_info_vram_total")
            if not (os.path.isfile(busy) and os.path.isfile(sclk)):
                continue
            vram = 0
            if os.path.isfile(vram_f):
                try:
                    with open(vram_f, "r", encoding="utf-8") as f:
                        vram = int(f.read().strip())
                except Exception:
                    vram = 0
            if vram > best_vram:
                best_vram = vram
                best_dev = d
        if not best_dev:
            raise RuntimeError("No AMD amdgpu sysfs device with pp_dpm_sclk found.")
        return best_dev

    @staticmethod
    def _find_hwmon(dev: str) -> str:
        for h in sorted(glob.glob(os.path.join(dev, "hwmon/hwmon*"))):
            if os.path.isfile(os.path.join(h, "power1_average")) or os.path.isfile(
                os.path.join(h, "power1_input")
            ):
                return h
        raise RuntimeError(f"No hwmon power sensor found under {dev}.")

    @staticmethod
    def _read_float(path: str) -> float:
        with open(path, "r", encoding="utf-8") as f:
            return float(f.read().strip())

    def _write(self, path: str, value: str) -> None:
        if not self.cfg.dry_run:
            with open(path, "w", encoding="utf-8") as f:
                f.write(value + "\n")

    def poll(self) -> Telemetry:
        util = self._read_float(os.path.join(self.dev_path, "gpu_busy_percent"))
        used = self._read_float(os.path.join(self.dev_path, "mem_info_vram_used")) / (1024 * 1024)
        total = self._read_float(os.path.join(self.dev_path, "mem_info_vram_total")) / (1024 * 1024)
        pwr_file = os.path.join(self.hwmon_path, "power1_average")
        if not os.path.isfile(pwr_file):
            pwr_file = os.path.join(self.hwmon_path, "power1_input")
        pwr = self._read_float(pwr_file) / 1e6
        return Telemetry(util, used, total, pwr)

    def apply(self, regime: Regime) -> str:
        dpm = os.path.join(self.dev_path, "power_dpm_force_performance_level")
        if regime == Regime.VRAM_RESIDENT:
            self._write(dpm, "manual")
            self._write(os.path.join(self.dev_path, "pp_dpm_sclk"), self.cfg.amd_sclk_low_idx)
            self._write(os.path.join(self.dev_path, "pp_dpm_mclk"), self.cfg.amd_mclk_idx)
            return f"manual low-sclk (sclk={self.cfg.amd_sclk_low_idx}, mclk={self.cfg.amd_mclk_idx})"
        # leave IDLE and offloaded MoE on auto DPM so hardware deep-sleep states still kick in during CPU stalls
        self._write(dpm, "auto")
        return "auto DPM"

    def restore(self) -> None:
        self._write(os.path.join(self.dev_path, "power_dpm_force_performance_level"), "auto")


def run_self_test() -> None:
    cfg = Config(hysteresis_ticks=2, dry_run=True)
    clf = RegimeClassifier(cfg)

    assert clf.update(Telemetry(95.0, 800.0, 24576.0, 45.0)) is None
    assert clf.current == Regime.IDLE

    assert clf.update(Telemetry(92.0, 14000.0, 24576.0, 240.0)) is None
    assert clf.update(Telemetry(94.0, 14000.0, 24576.0, 242.0)) == Regime.VRAM_RESIDENT

    # single transient dip shouldn't flap
    assert clf.update(Telemetry(35.0, 18000.0, 24576.0, 60.0)) is None
    assert clf.update(Telemetry(90.0, 14000.0, 24576.0, 180.0)) is None
    assert clf.current == Regime.VRAM_RESIDENT

    assert clf.update(Telemetry(32.0, 20000.0, 24576.0, 55.0)) is None
    assert clf.update(Telemetry(28.0, 20000.0, 24576.0, 52.0)) == Regime.OFFLOADED_MOE

    assert clf.update(Telemetry(2.0, 20000.0, 24576.0, 25.0)) is None
    assert clf.update(Telemetry(1.0, 20000.0, 24576.0, 22.0)) == Regime.IDLE

    print("PASS: jt-dvfsd self-test passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Background GPU DVFS daemon for local LLM inference")
    parser.add_argument("--backend", choices=["auto", "nvidia", "amd"], default="auto")
    parser.add_argument("--gpu-index", type=int, default=0, help="NVIDIA GPU index (default: 0)")
    parser.add_argument("--nv-vram-cap", type=int, default=2100, help="NVIDIA VRAM-resident SM cap (MHz)")
    parser.add_argument("--nv-offload-cap", type=int, default=900, help="NVIDIA offloaded MoE SM cap (MHz)")
    parser.add_argument("--amd-card", default="", help="Explicit DRM card (e.g. card1); default auto-picks largest VRAM")
    parser.add_argument("--amd-sclk", default="1", help="AMD pp_dpm_sclk index for VRAM-resident decode (default: 1)")
    parser.add_argument("--amd-mclk", default="3", help="AMD pp_dpm_mclk index for VRAM-resident decode (default: 3)")
    parser.add_argument("--dry-run", action="store_true", help="Log regime transitions without writing clocks")
    parser.add_argument("--self-test", action="store_true", help="Run state-machine self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = Config(
        gpu_index=args.gpu_index,
        nv_vram_cap_mhz=args.nv_vram_cap,
        nv_offload_cap_mhz=args.nv_offload_cap,
        amd_card=args.amd_card,
        amd_sclk_low_idx=args.amd_sclk,
        amd_mclk_idx=args.amd_mclk,
        dry_run=args.dry_run,
    )

    if args.backend == "nvidia" or (args.backend == "auto" and shutil.which("nvidia-smi")):
        backend = NvidiaBackend(cfg)
        bname = "NVIDIA (nvidia-smi)"
    else:
        backend = AmdSysfsBackend(cfg)
        bname = f"AMD sysfs ({backend.dev_path})"

    clf = RegimeClassifier(cfg)
    running = True

    def handle_sig(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    mode_tag = " [DRY-RUN]" if cfg.dry_run else ""
    print(f"jt-dvfsd started on {bname}{mode_tag}", flush=True)

    try:
        while running:
            t = backend.poll()
            new_regime = clf.update(t)
            if new_regime is not None:
                action = backend.apply(new_regime)
                ts = time.strftime("%H:%M:%S")
                print(
                    f"[{ts}] {new_regime.value:13s} | util={t.gpu_util_pct:5.1f}% "
                    f"vram={t.mem_used_mib:6.0f}MiB pwr={t.power_w:5.1f}W -> {action}",
                    flush=True,
                )
            time.sleep(cfg.poll_interval_s)
    finally:
        backend.restore()
        print("jt-dvfsd stopped; restored GPU clocks to auto.", flush=True)


if __name__ == "__main__":
    main()
