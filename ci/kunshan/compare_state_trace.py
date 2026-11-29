#!/usr/bin/env python3
"""Compare UNs state-update traces from a CPU arm and a HIP arm.

Each trace file is produced by UNsUpdate::DumpUpdatedStateTrace (enabled by
ONEFLOW_UNS_STAGE_TRACE_FILE) and contains a sequence of binary records:

    magic "OFSTG01" (8 bytes)
    uint32 kind=3, sequence, uint32 nEquations, uint32 nArrays
    int32  outerStep, gridLevel
    uint64 nItems
    nEquations * nItems * double   (equation-major conserved state)

Records are grouped by MPI rank in the filename.  This tool pairs cpu/HIP
files for the same rank, then for each outerStep present in both finds the
first cell/equation whose value differs.  It reports the step where the two
arms first diverge and whether the arm froze (identical state across two
consecutive updates).  That distinguishes "the kernel computed a wrong value"
from "the state stopped being updated".
"""
import argparse
import struct
import sys
from pathlib import Path

MAGIC = b"OFSTG01"
HDR = struct.Struct("<8sIIiiIIQ")  # magic, kind, seq, step, level, nEq, nArrays, nItems


def read_records(path):
    data = path.read_bytes()
    off = 0
    out = []
    while off < len(data):
        if off + HDR.size > len(data):
            raise ValueError(f"truncated header in {path} at {off}")
        magic, kind, seq, step, level, neq, narrays, nitems = HDR.unpack_from(data, off)
        off += HDR.size
        if magic != MAGIC or kind != 1 or neq <= 0 or nitems <= 0:
            raise ValueError(f"unexpected record header in {path}: {magic!r} {kind} {narrays}")
        nbytes = neq * nitems * 8
        if off + nbytes > len(data):
            raise ValueError(f"truncated payload in {path} at {off}")
        vals = struct.unpack_from(f"<{neq * nitems}d", data, off)
        off += nbytes
        out.append({"seq": seq, "neq": neq, "step": step, "level": level,
                    "nitems": nitems, "values": vals})
    return out


def compare(cpu, hip, tol):
    # One record per update call; there may be several per outer step (RK/sweeps).
    # Align by sequence number, which is per-rank and monotonic.
    cmap = {r["seq"]: r for r in cpu}
    hmap = {r["seq"]: r for r in hip}
    common = sorted(set(cmap) & set(hmap))
    if not common:
        print("NO_COMMON_RECORDS")
        return 1
    print(f"records: cpu={len(cpu)} hip={len(hip)} common={len(common)}")
    first = None
    for seq in common:
        c, h = cmap[seq], hmap[seq]
        if (c["neq"], c["nitems"]) != (h["neq"], h["nitems"]):
            print(f"seq={seq} SHAPE_MISMATCH {c['neq']}x{c['nitems']} vs {h['neq']}x{h['nitems']}")
            return 1
        worst = 0.0
        worst_idx = -1
        for i, (cv, hv) in enumerate(zip(c["values"], h["values"])):
            d = abs(cv - hv)
            if d > worst:
                worst, worst_idx = d, i
        eq = worst_idx // c["nitems"] if worst_idx >= 0 else -1
        cell = worst_idx % c["nitems"] if worst_idx >= 0 else -1
        flag = "PASS" if worst <= tol else "DIVERGE"
        print(f"seq={seq} step={c['step']} worst={worst:.6e} eq={eq} cell={cell} {flag}")
        if worst > tol and first is None:
            first = (seq, c["step"], worst, eq, cell)

    # Freeze check: identical consecutive HIP records (per rank) after step 1.
    hip_seq = sorted(hmap)
    freezes = []
    for a, b in zip(hip_seq, hip_seq[1:]):
        ra, rb = hmap[a], hmap[b]
        if ra["values"] == rb["values"]:
            freezes.append((a, b, ra["step"], rb["step"]))
    if freezes:
        print("HIP_FREEZE consecutive identical records:", freezes[:6])

    if first:
        print(f"FIRST_DIVERGENCE seq={first[0]} step={first[1]} worst={first[2]:.6e} eq={first[3]} cell={first[4]}")
        return 0
    print("ALL_PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cpu_dir", type=Path)
    ap.add_argument("hip_dir", type=Path)
    ap.add_argument("--tol", type=float, default=1e-12)
    args = ap.parse_args()
    cpu_files = sorted(args.cpu_dir.glob("state-cpu-q-*.trace"))
    hip_files = sorted(args.hip_dir.glob("state-hip-q-*.trace"))
    if not cpu_files or not hip_files:
        print(f"NO_TRACES cpu={len(cpu_files)} hip={len(hip_files)}", file=sys.stderr)
        return 2
    rc = 0
    for cf in cpu_files:
        rank = cf.name.split("q-")[1].split(".")[0]
        hf = args.hip_dir / f"state-hip-q-{rank}.trace"
        if not hf.exists():
            print(f"MISSING_HIP rank={rank}")
            rc = 2
            continue
        print(f"=== rank {rank} ===")
        rc |= compare(read_records(cf), read_records(hf), args.tol)
    return rc


if __name__ == "__main__":
    sys.exit(main())
