#!/usr/bin/env python3
"""
Stage tail 1 MiB-aligned GGUF expert slabs onto a secondary drive for dual-drive
io_uring prefill striping (JTSTRP01 v1, lossless read-only copy from GGUF shards).

Usage:
  python3 scripts/jt-stripe.py /path/to/model_dir -o /mnt/nvme2/model_stripe.bin --layers 2-44 --ratio 0.33
"""

import argparse
import glob
import hashlib
import os
import re
import struct

GGML_TYPE_INFO = {
    0: (1, 4),      # f32
    1: (1, 2),      # f16
    2: (32, 18),    # q4_0
    3: (32, 20),    # q4_1
    6: (32, 22),    # q5_0
    7: (32, 24),    # q5_1
    8: (32, 34),    # q8_0
    9: (32, 36),    # q8_1
    10: (256, 84),  # q2_K
    11: (256, 110), # q3_K
    12: (256, 144), # q4_K
    13: (256, 176), # q5_K
    14: (256, 210), # q6_K
    15: (256, 296), # q8_K
    16: (256, 66),  # iq2_xxs
    17: (256, 74),  # iq2_xs
    18: (256, 98),  # iq3_xxs
    19: (256, 50),  # iq1_s
    20: (32, 18),   # iq4_nl
    21: (256, 110), # iq3_s
    22: (256, 82),  # iq2_s
    23: (256, 136), # iq4_xs
    24: (1, 1),     # i8
    25: (1, 2),     # i16
    26: (1, 4),     # i32
    27: (1, 8),     # i64
    28: (1, 8),     # f64
    29: (256, 56),  # iq1_m
    30: (1, 2),     # bf16
    36: (1, 1),     # i2_s
    39: (32, 17),   # mxfp4
    40: (64, 36),   # nvfp4
    41: (128, 18),  # q1_0_g128
    42: (64, 18),   # q2_0
    43: (1, 1),     # f8_e4m3
    133: (32, 26),  # q6_0
    134: (64, 13),  # iq1_bn
    135: (64, 16),  # iq2_bn
    137: (256, 76), # iq2_k
    138: (256, 110),# iq3_k
    139: (256, 144),# iq4_k
    140: (256, 176),# iq5_k
    141: (256, 212),# iq6_k
    142: (128, 34), # pq2_0
    143: (128, 28), # ptq1_0
    144: (256, 136),# iq4_ks
    145: (256, 70), # iq2_ks
    146: (256, 128),# iq4_kss
    152: (256, 168),# iq5_ks
    153: (256, 68), # iq2_kt
    154: (256, 100),# iq3_kt
    155: (256, 128),# iq4_kt
    156: (256, 102),# iq3_ks
    157: (256, 86), # iq2_kl
    158: (256, 56), # iq1_kt
    159: (128, 18), # q1_0_g128_r8
    160: (128, 34), # pq2_0_r8
    161: (128, 28), # ptq1_0_r8
    162: (128, 26), # tqk6
    163: (128, 30), # tqk7
    164: (128, 34), # tq2_t
    165: (128, 42), # tqp5
    166: (128, 50), # tqp6
    167: (128, 58), # tqp7
    168: (64, 36),  # nvfp4_ks
    169: (1, 1),    # f8_e4m3_ks
    170: (128, 132),# f8_e4m3_b128
    171: (128, 65), # iq4_nt
    172: (128, 49), # iq3_nt
    202: (32, 18),  # q4_0_r8
    206: (32, 22),  # q5_0_r4
    208: (32, 34),  # q8_0_r8
    210: (256, 84), # q2_k_r4
    211: (256, 110),# q3_k_r4
    212: (256, 144),# q4_k_r4
    213: (256, 176),# q5_k_r4
    214: (256, 210),# q6_k_r4
    216: (256, 66), # iq2_xxs_r4
    217: (256, 74), # iq2_xs_r4
    218: (256, 98), # iq3_xxs_r4
    219: (32, 6),   # iq1_s_r4
    220: (32, 18),  # iq4_nl_r4
    221: (256, 110),# iq3_s_r4
    222: (256, 82), # iq2_s_r4
    223: (256, 136),# iq4_xs_r8
    229: (32, 7),   # iq1_m_r4
    230: (1, 2),    # bf16_r16
    233: (32, 26),  # q6_0_r4
}


def resolve_shards(path):
    if os.path.isdir(path):
        shards = sorted(glob.glob(os.path.join(path, "*.gguf")))
        if not shards:
            raise SystemExit(f"no .gguf files found in {path}")
        return shards
    if not os.path.isfile(path):
        raise SystemExit(f"path not found: {path}")
    m = re.match(r"^(.*)-\d{5}-of-\d{5}\.gguf$", path)
    if m:
        shards = sorted(glob.glob(f"{m.group(1)}-*-of-*.gguf"))
        if shards:
            return shards
    return [path]


def read_gguf_tensors(path):
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        magic, _ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise SystemExit(f"not a GGUF file: {path}")

        def rstr():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rval(t):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return struct.unpack("<B", f.read(1))[0] != 0
            if t == 8: return rstr()
            if t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(ln)]
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unknown GGUF kv type {t}")

        align = 32
        for _ in range(n_kv):
            k = rstr()
            t = struct.unpack("<I", f.read(4))[0]
            v = rval(t)
            if k == "general.alignment":
                align = int(v)

        raw = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, offs = struct.unpack("<IQ", f.read(12))
            raw.append((name, dims, ttype, offs))

        pos = f.tell()
        data_start = (pos + align - 1) // align * align

    by_off = sorted(raw, key=lambda r: r[3])
    next_off_map = {}
    for i, (name, _dims, _ttype, offs) in enumerate(by_off):
        next_off_map[name] = (by_off[i + 1][3] - offs) if i + 1 < len(by_off) else (fsize - (data_start + offs))

    out = {}
    for name, dims, ttype, offs in raw:
        if ttype in GGML_TYPE_INFO:
            blck, tsz = GGML_TYPE_INFO[ttype]
            nelem = 1
            for d in dims:
                nelem *= d
            nbytes = (nelem // blck) * tsz
        else:
            nbytes = next_off_map[name]
        out[name] = {
            "dims": dims,
            "type": ttype,
            "file_offs": data_start + offs,
            "nbytes": nbytes,
        }
    return out


def parse_layers(spec, available):
    if not spec or spec.lower() == "all":
        return sorted(available)
    avail_set = set(available)
    res = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for x in range(int(a), int(b) + 1):
                if x in avail_set:
                    res.add(x)
        else:
            x = int(part)
            if x in avail_set:
                res.add(x)
    return sorted(res)


def main():
    ap = argparse.ArgumentParser(description="Stage tail GGUF slabs onto a second drive for dual-drive prefill striping.")
    ap.add_argument("gguf", help="GGUF file, first shard, or directory containing .gguf shards")
    ap.add_argument("-o", "--out", required=True, help="Output stripe file path on secondary drive")
    ap.add_argument("--layers", default="all", help="Layers to stage (e.g. '2-44' or 'all', default: all)")
    ap.add_argument("--ratio", type=float, default=0.33, help="Fraction of slabs per layer to stage (default: 0.33)")
    ap.add_argument("--slab-mib", type=int, default=1, help="Slab size in MiB; must match JT_PREFILL_SLAB_MIB (default: 1)")
    ap.add_argument("--mode", choices=["tail", "spread"], default="tail",
                    help="Slab selection mode: tail (default, contiguous tail per layer) or spread (even across expert tiles)")
    ap.add_argument("--dry-run", action="store_true", help="Inspect staged slab count and size without writing")
    ap.add_argument("--no-verify", action="store_true", help="Skip sampled SHA-256 readback check")
    args = ap.parse_args()

    if not (0.0 < args.ratio <= 1.0):
        raise SystemExit(f"--ratio must be in (0, 1], got {args.ratio}")

    shards = resolve_shards(args.gguf)
    print(f"Found {len(shards)} GGUF shard(s): {[os.path.basename(s) for s in shards]}")

    all_tensors = {}
    for fidx, sp in enumerate(shards):
        tmap = read_gguf_tensors(sp)
        for name, info in tmap.items():
            info["file_idx"] = fidx
            all_tensors[name] = info

    avail_layers = sorted({
        int(m.group(1))
        for name in all_tensors
        for m in [re.match(r"^blk\.(\d+)\.ffn_(?:up_gate|gate|up|down)_exps\.weight$", name)]
        if m
    })
    if not avail_layers:
        raise SystemExit("no MoE expert tensors found")

    n_layers_total = max(avail_layers) + 1
    layers = parse_layers(args.layers, avail_layers)
    if not layers:
        raise SystemExit(f"no matching layers for --layers={args.layers!r}")

    rec_align = 1048576
    slab_bytes = args.slab_mib * rec_align
    staged = []
    n_parts_ref = None

    for il in layers:
        # match layer_experts() order and build_prefill_slabs() slab boundaries in src/llama-moe-cache.cpp
        parts = []
        ug = f"blk.{il}.ffn_up_gate_exps.weight"
        g  = f"blk.{il}.ffn_gate_exps.weight"
        u  = f"blk.{il}.ffn_up_exps.weight"
        d  = f"blk.{il}.ffn_down_exps.weight"
        if ug in all_tensors:
            parts.append(all_tensors[ug])
        else:
            if g in all_tensors: parts.append(all_tensors[g])
            if u in all_tensors: parts.append(all_tensors[u])
        if d in all_tensors:
            parts.append(all_tensors[d])
        if not parts:
            raise SystemExit(f"no expert tensors for layer {il}")
        if n_parts_ref is None:
            n_parts_ref = len(parts)

        layer_slabs = []
        for ip, info in enumerate(parts):
            part_start = info["file_offs"]
            part_end = part_start + info["nbytes"]
            aligned_end = (part_end + 4095) & ~4095
            off = part_start & ~(rec_align - 1)
            while off < part_end:
                next_off = off + slab_bytes
                r_end = min(next_off, aligned_end)
                layer_slabs.append((il, ip, off, info["file_idx"], r_end - off))
                off = next_off

        k_stage = min(len(layer_slabs), max(1, int(round(len(layer_slabs) * args.ratio))))
        if args.mode == "spread":
            n_sl = len(layer_slabs)
            # Bresenham spread so every sub-layer expert tile receives ~ratio on drive 1
            for si in range(n_sl):
                if ((si + 1) * k_stage) // n_sl > (si * k_stage) // n_sl:
                    staged.append(layer_slabs[si])
        else:
            staged.extend(layer_slabs[-k_stage:])

    entry_size = 32  # <IIQIIQ
    meta_end = 4096 + len(staged) * entry_size
    data_offset = (meta_end + rec_align - 1) // rec_align * rec_align

    cur_off = data_offset
    records = []
    for (il, ip, src_off, fidx, rlen) in staged:
        records.append((il, ip, src_off, fidx, rlen, cur_off))
        cur_off += (rlen + 4095) & ~4095

    print(f"Staging {len(records)} slabs across {len(layers)}/{n_layers_total} layers "
          f"(ratio={args.ratio:.3f}, parts={n_parts_ref}, slab={args.slab_mib} MiB) "
          f"-> {args.out} ({cur_off / (1024**3):.3f} GiB)")

    if args.dry_run:
        print("Dry run complete.")
        return

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fhs = [open(sp, "rb") for sp in shards]
    h_write = hashlib.sha256()
    try:
        with open(args.out, "wb") as out:
            hdr = struct.pack("<8sIIIIIIQ", b"JTSTRP01", 1, n_layers_total, n_parts_ref,
                              args.slab_mib, len(records), 0, data_offset)
            out.write(hdr + b"\x00" * (4096 - len(hdr)))
            for rec in records:
                out.write(struct.pack("<IIQIIQ", *rec))
            pad = data_offset - out.tell()
            if pad:
                out.write(b"\x00" * pad)

            for idx, (_il, _ip, src_off, fidx, rlen, dst_off) in enumerate(records):
                assert out.tell() == dst_off
                fh = fhs[fidx]
                fh.seek(src_off)
                buf = fh.read(rlen)
                if len(buf) < rlen:
                    buf += b"\x00" * (rlen - len(buf))
                out.write(buf)
                pad_r = ((rlen + 4095) & ~4095) - rlen
                if pad_r:
                    out.write(b"\x00" * pad_r)
                if idx % 250 == 0:
                    h_write.update(buf)

            out.flush()
            os.fsync(out.fileno())
    finally:
        for fh in fhs:
            fh.close()

    if not args.no_verify:
        h_read = hashlib.sha256()
        with open(args.out, "rb") as vf:
            for idx, (_il, _ip, _src_off, _fidx, rlen, dst_off) in enumerate(records):
                if idx % 250 == 0:
                    vf.seek(dst_off)
                    h_read.update(vf.read(rlen))
        if h_read.hexdigest() != h_write.hexdigest():
            raise SystemExit("read-back SHA-256 mismatch!")
        print(f"Sampled SHA-256 verified: {h_read.hexdigest()[:16]}")

    print(f"Done: {args.out} ({os.path.getsize(args.out) / (1024**3):.3f} GiB)")


if __name__ == "__main__":
    main()
