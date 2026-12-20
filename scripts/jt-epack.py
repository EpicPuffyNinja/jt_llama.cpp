#!/usr/bin/env python3
"""
Pack MoE expert tensors (gate/up/down) from GGUF shard(s) into a single
aligned contiguous .epack sidecar (JTEPK001 v1 uniform, or JTEPK002 v2
per-layer descriptor for mixed-quant / leading-dense models) for 1-SQE io_uring decode.

Usage:
  python3 scripts/jt-epack.py /path/to/model_dir -o /mnt/nvme/model.epack
  python3 scripts/jt-epack.py /path/to/model-00001-of-00004.gguf -o model.epack --stride-mib 4
"""

import argparse
import glob
import os
import re
import struct
import sys

# (block_size, type_size_bytes) from ggml_type_traits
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
    # if user passed shard 00001-of-0000N, grab all siblings automatically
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

    # fall back to next-tensor offset delta if we ever hit an unknown quant id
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


def align_up(x, a):
    return (x + a - 1) // a * a


def main():
    ap = argparse.ArgumentParser(description="Pack MoE expert weights from GGUF shards into a contiguous .epack sidecar.")
    ap.add_argument("gguf", help="GGUF file, first shard, or directory containing .gguf shards")
    ap.add_argument("-o", "--out", required=True, help="Output .epack file path")
    ap.add_argument("--stride-mib", type=int, default=-1,
                    help="Record stride alignment in MiB (-1 = auto: 4 for v1 uniform, 1 for v2 mixed; 0 = 4 KiB compact)")
    ap.add_argument("--v2", action="store_true", help="Force JTEPK002 v2 per-layer table format")
    ap.add_argument("--dry-run", action="store_true", help="Inspect layout and print sizes without writing")
    ap.add_argument("--no-verify", action="store_true", help="Skip sampled byte-exact readback check")
    args = ap.parse_args()

    shards = resolve_shards(args.gguf)
    print(f"Found {len(shards)} GGUF shard(s): {[os.path.basename(s) for s in shards]}")

    all_tensors = {}
    for fidx, sp in enumerate(shards):
        tmap = read_gguf_tensors(sp)
        for name, info in tmap.items():
            info["file_idx"] = fidx
            all_tensors[name] = info

    # discover total layer count and MoE layers from tensor names
    moe_layer_ids = set()
    all_layer_ids = set()
    for name in all_tensors:
        m_any = re.match(r"^blk\.(\d+)\.", name)
        if m_any:
            all_layer_ids.add(int(m_any.group(1)))
        m = re.match(r"^blk\.(\d+)\.ffn_(?:up_gate|gate|up|down)_exps\.weight$", name)
        if m:
            moe_layer_ids.add(int(m.group(1)))
    if not moe_layer_ids:
        raise SystemExit("no MoE expert tensors (blk.*.ffn_*_exps.weight) found")

    n_layers = max(all_layer_ids | moe_layer_ids) + 1

    # match layer_experts() part order in src/llama-moe-cache.cpp
    locs = []
    n_expert = None
    for il in range(n_layers):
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

        if len(parts) > 4:
            raise SystemExit(f"epack supports at most 4 parts per expert (layer {il} has {len(parts)})")
        for p in parts:
            if len(p["dims"]) < 3:
                raise SystemExit(f"expected 3D expert tensor at layer {il}, got dims={p['dims']}")
            ne = int(p["dims"][-1])
            if n_expert is None:
                n_expert = ne
            elif ne != n_expert:
                raise SystemExit(f"mismatched expert count at layer {il}: {ne} vs {n_expert}")
        locs.append(parts)

    first_moe = min(moe_layer_ids)
    ref_parts = [p["nbytes"] // n_expert for p in locs[first_moe]]
    is_uniform = (len(moe_layer_ids) == n_layers)
    if is_uniform:
        for il in range(n_layers):
            cur = [p["nbytes"] // n_expert for p in locs[il]]
            if cur != ref_parts:
                is_uniform = False
                break

    use_v2 = args.v2 or (not is_uniform)
    stride_mib = args.stride_mib
    if stride_mib < 0:
        stride_mib = 1 if use_v2 else 4

    if not use_v2:
        n_parts = len(locs[0])
        part_sizes = [0, 0, 0, 0]
        part_offs = [0, 0, 0, 0]
        rec_sum = 0
        for ip in range(n_parts):
            sz0 = locs[0][ip]["nbytes"] // n_expert
            part_sizes[ip] = sz0
            part_offs[ip] = rec_sum
            rec_sum += sz0

        read_len = align_up(rec_sum, 4096)
        if stride_mib > 0:
            stride_unit = stride_mib * 1048576
            record_stride = align_up(read_len, stride_unit)
            data_offset = record_stride
        else:
            record_stride = read_len
            data_offset = 4096

        total_bytes = data_offset + n_layers * n_expert * record_stride
        print(f"Layout (JTEPK001 v1): {n_layers} layers x {n_expert} experts x {n_parts} parts")
        print(f"  part_sizes={part_sizes[:n_parts]} sum={rec_sum} read_len={read_len} "
              f"record_stride={record_stride} data_offset={data_offset} total={total_bytes / (1024**3):.2f} GiB")

        if args.dry_run:
            print("Dry run complete.")
            return

        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        hdr = struct.pack(
            "<8sIIIIQQQ4Q4Q",
            b"JTEPK001", 1, n_layers, n_expert, n_parts,
            record_stride, data_offset, read_len,
            *part_sizes, *part_offs,
        )

        fhs = [open(sp, "rb") for sp in shards]
        try:
            with open(args.out, "wb") as out:
                out.write(hdr)
                out.write(b"\x00" * (data_offset - len(hdr)))

                rec = bytearray(record_stride)
                rec_mv = memoryview(rec)

                for il in range(n_layers):
                    tbufs = []
                    for ip in range(n_parts):
                        info = locs[il][ip]
                        fh = fhs[info["file_idx"]]
                        fh.seek(info["file_offs"])
                        buf = fh.read(part_sizes[ip] * n_expert)
                        if len(buf) != part_sizes[ip] * n_expert:
                            raise SystemExit(f"short read at L{il} part {ip}")
                        tbufs.append(memoryview(buf))

                    for e in range(n_expert):
                        for ip in range(n_parts):
                            psz = part_sizes[ip]
                            po = part_offs[ip]
                            rec_mv[po:po + psz] = tbufs[ip][e * psz:(e + 1) * psz]
                        out.write(rec_mv)

                    if (il + 1) % 10 == 0 or il == n_layers - 1:
                        print(f"  packed layer {il + 1}/{n_layers}", flush=True)

                out.flush()
                os.fsync(out.fileno())

            if not args.no_verify:
                sample_layers = sorted({0, n_layers // 2, n_layers - 1})
                sample_experts = sorted({0, n_expert // 2, n_expert - 1})
                with open(args.out, "rb") as vf:
                    for il in sample_layers:
                        for e in sample_experts:
                            vf.seek(data_offset + (il * n_expert + e) * record_stride)
                            got = vf.read(rec_sum)
                            for ip in range(n_parts):
                                info = locs[il][ip]
                                psz = part_sizes[ip]
                                po = part_offs[ip]
                                fh = fhs[info["file_idx"]]
                                fh.seek(info["file_offs"] + e * psz)
                                want = fh.read(psz)
                                if got[po:po + psz] != want:
                                    raise SystemExit(f"VERIFY MISMATCH at L{il} E{e} part {ip}")
                print(f"Verified {len(sample_layers) * len(sample_experts)} sampled experts bit-exact.")
        finally:
            for fh in fhs:
                fh.close()

        print(f"Done: {args.out} ({os.path.getsize(args.out) / (1024**3):.2f} GiB)")
        return

    # JTEPK002 v2: per-layer descriptor table supporting mixed-quant and dense layers
    table_offset = 4096
    entry_size = 88  # <IIQQ4Q4Q
    layer_align = 1048576 if stride_mib > 0 else 4096
    data_offset = align_up(table_offset + n_layers * entry_size, layer_align)

    descs = []
    cur_off = data_offset
    max_parts = 0
    max_read_len = 0
    max_record_stride = 0
    raw_moe_bytes = 0
    distinct_sigs = {}

    for il in range(n_layers):
        parts = locs[il]
        n_parts = len(parts)
        if n_parts == 0:
            descs.append((0, 0, 0, 0, [0, 0, 0, 0], [0, 0, 0, 0], 0))
            continue
        max_parts = max(max_parts, n_parts)
        part_sizes = [0, 0, 0, 0]
        part_offs = [0, 0, 0, 0]
        rec_sum = 0
        for ip in range(n_parts):
            psz = parts[ip]["nbytes"] // n_expert
            part_sizes[ip] = psz
            part_offs[ip] = rec_sum
            rec_sum += psz
        read_len = align_up(rec_sum, 4096)
        if stride_mib > 0:
            record_stride = align_up(read_len, stride_mib * 1048576)
        else:
            record_stride = read_len
        cur_off = align_up(cur_off, layer_align)
        layer_offset = cur_off
        cur_off += n_expert * record_stride
        raw_moe_bytes += n_expert * rec_sum
        max_read_len = max(max_read_len, read_len)
        max_record_stride = max(max_record_stride, record_stride)
        sig = tuple(part_sizes[:n_parts])
        distinct_sigs.setdefault(sig, []).append(il)
        descs.append((n_parts, read_len, layer_offset, record_stride, part_sizes, part_offs, rec_sum))

    total_bytes = cur_off
    pad_ratio = total_bytes / max(1, raw_moe_bytes)
    print(f"Layout (JTEPK002 v2): {len(moe_layer_ids)}/{n_layers} MoE layers x {n_expert} experts (max_parts={max_parts}, stride_mib={stride_mib})")
    print(f"  distinct layer quants={len(distinct_sigs)}, max_read_len={max_read_len / 1048576:.3f} MiB, "
          f"max_stride={max_record_stride / 1048576:.2f} MiB, total={total_bytes / (1024**3):.2f} GiB ({pad_ratio:.3f}x raw)")

    if args.dry_run:
        print("Dry run complete.")
        return

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    hdr_v2 = struct.pack(
        "<8sIIIIQQQQ",
        b"JTEPK002", 2, n_layers, n_expert, max_parts,
        table_offset, data_offset, max_read_len, max_record_stride,
    )

    fhs = [open(sp, "rb") for sp in shards]
    try:
        with open(args.out, "wb", buffering=16 * 1024 * 1024) as out:
            out.write(hdr_v2)
            out.write(b"\x00" * (table_offset - len(hdr_v2)))
            for (n_parts, read_len, layer_offset, record_stride, part_sizes, part_offs, _rec_sum) in descs:
                out.write(struct.pack(
                    "<IIQQ4Q4Q",
                    n_parts, read_len, layer_offset, record_stride,
                    *part_sizes, *part_offs,
                ))
            pad0 = data_offset - out.tell()
            if pad0:
                out.write(b"\x00" * pad0)

            done_moe = 0
            for il in range(n_layers):
                n_parts, read_len, layer_offset, record_stride, part_sizes, part_offs, _rec_sum = descs[il]
                if n_parts == 0:
                    continue
                pad_l = layer_offset - out.tell()
                if pad_l:
                    out.write(b"\x00" * pad_l)

                tbufs = []
                for ip in range(n_parts):
                    info = locs[il][ip]
                    fh = fhs[info["file_idx"]]
                    fh.seek(info["file_offs"])
                    buf = fh.read(part_sizes[ip] * n_expert)
                    if len(buf) != part_sizes[ip] * n_expert:
                        raise SystemExit(f"short read at L{il} part {ip}")
                    tbufs.append(memoryview(buf))

                rec = bytearray(record_stride)
                rec_mv = memoryview(rec)
                for e in range(n_expert):
                    for ip in range(n_parts):
                        psz = part_sizes[ip]
                        po = part_offs[ip]
                        rec_mv[po:po + psz] = tbufs[ip][e * psz:(e + 1) * psz]
                    out.write(rec_mv)

                done_moe += 1
                if done_moe % 10 == 0 or done_moe == len(moe_layer_ids):
                    print(f"  packed MoE layer {done_moe}/{len(moe_layer_ids)} (L{il:02d})", flush=True)

            out.flush()
            os.fsync(out.fileno())

        if not args.no_verify:
            sample_layers = sorted({ils[0] for ils in distinct_sigs.values()} | {min(moe_layer_ids), max(moe_layer_ids)})
            sample_experts = sorted({0, n_expert // 2, n_expert - 1})
            with open(args.out, "rb") as vf:
                for il in sample_layers:
                    n_parts, _rlen, layer_offset, record_stride, part_sizes, part_offs, rec_sum = descs[il]
                    for e in sample_experts:
                        vf.seek(layer_offset + e * record_stride)
                        got = vf.read(rec_sum)
                        for ip in range(n_parts):
                            info = locs[il][ip]
                            psz = part_sizes[ip]
                            po = part_offs[ip]
                            fh = fhs[info["file_idx"]]
                            fh.seek(info["file_offs"] + e * psz)
                            want = fh.read(psz)
                            if got[po:po + psz] != want:
                                raise SystemExit(f"VERIFY MISMATCH at L{il} E{e} part {ip}")
            print(f"Verified {len(sample_layers) * len(sample_experts)} sampled experts across {len(sample_layers)} layers bit-exact.")
    finally:
        for fh in fhs:
            fh.close()

    print(f"Done: {args.out} ({os.path.getsize(args.out) / (1024**3):.2f} GiB)")


if __name__ == "__main__":
    main()
