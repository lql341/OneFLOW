#!/usr/bin/env python3
"""Summarise the ONEFLOW_TRACE_POINTS NaN diagnostics of the 8-zone LU-SGS path.

Input: the ``trace-lines.txt`` written by the Kunshan ``of-nantrace.slurm`` job
(each line prefixed with ``<arm>: ``), or any log carrying these markers:

  TRACE_UPD / TRACE_UPD_POST   per-step non-finite census of every field the
                               host update chain reads (UNsUpdate.cpp)
  TRACE_UPD*_SICK              full row of the first non-finite cell
  TRACE_RHS                    residual census after INV / VIS / SRC (NsRhs.cpp)
  TRACE_LUSGS                  dq census through the implicit step
  TRACE_LUSGS_WRITENAN         first cell whose fresh dq is non-finite
  TRACE_LUSGS_FACENAN          first face whose rhs0 turns non-finite, with
                               its complete input row (UNsLusgs.cpp)
  TRACE_ZEROGHOST              zero-state host ghosts, split boundary/interface
  Warning : non-physical state NsUpdate non-physical / non-finite report

Output is a per-(arm, step, tag, rank) census table plus every sick row.  The
tool only reads; it is the quick way to see which field first turns non-finite
and where, without re-reading the two full logs.
"""
import re
import sys
from collections import defaultdict

CENSUS = re.compile(
    r"^(?P<arm>cpu|hip): TRACE_UPD(?P<post>_POST)? step=(?P<step>\d+) inner=\d+ "
    r"rank=(?P<rank>\d+) zid=(?P<zid>\d+) nCells=(?P<ncells>\d+) nTCell=(?P<ntcell>\d+)"
)
NF = re.compile(
    r"nf_(\w+)(?:=(\?|\d+))?"
    r"(?:\(first eq(-?\d+) cell (-?\d+) (ghost|owned) = (\S+) bits=0x([0-9a-f]+)\))?"
)
SICK = re.compile(
    r"^(?P<arm>cpu|hip): (TRACE_UPD(?:_POST)?_SICK|TRACE_RHS|TRACE_LUSGS|"
    r"TRACE_LUSGS_WRITENAN|TRACE_LUSGS_FACENAN|TRACE_ZEROGHOST|"
    r"Warning : non-physical state) "
)
COLUMNS = ("q", "dq", "res", "dqdx", "dqdy", "dqdz", "gama", "timestep",
           "invsr", "vissr", "impsr", "visl", "vist", "tempr", "bc_q", "bcdqdx",
           "turbq", "turbdq", "turbres", "turbdqdx", "turbimpsr")
SHOWN = ("q", "dq", "res", "dqdx", "visl", "vist", "impsr")


def main(path):
    rows = defaultdict(dict)
    sick = []
    arms = set()
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        if not line.startswith(("cpu: ", "hip: ")):
            continue
        arms.add(line[:3])
        m = CENSUS.match(line)
        if m:
            tag = "POST" if m.group("post") else "PRE "
            key = (m.group("arm"), int(m.group("step")), tag, int(m.group("rank")))
            for name, count, eq, cell, kind, value, bits in NF.findall(line):
                rows[key][name] = (count, eq, cell, kind, value, bits)
            rows[key]["_zid"] = m.group("zid")
            continue
        if SICK.match(line):
            sick.append(line)

    header = "arm  step tag rank zid " + " ".join(f"{'nf_' + n:>9}" for n in SHOWN) + "  first"
    print(header)
    print("-" * len(header))
    for key in sorted(rows, key=lambda k: (k[2].strip() == "POST", k[0], k[1], k[2], k[3])):
        arm, step, tag, rank = key
        f = rows[key]
        counts = [f.get(n, ("?",))[0] for n in SHOWN]
        first = ""
        for n in COLUMNS:
            c = f.get(n)
            if c and c[0] not in ("?", "0"):
                first = f"{n}: eq{c[1]} cell {c[2]} {c[3]} bits 0x{c[5]}"
                break
        print(f"{arm:<4} {step:>4} {tag} {rank:>4} {f.get('_zid', '?'):>3} "
              + " ".join(f"{c:>12}" for c in counts) + f"  {first}")
    print()
    zero = [s for s in sick if "TRACE_ZEROGHOST" in s]
    lusgs = [s for s in sick if "TRACE_LUSGS" in s and "WRITENAN" not in s and "FACENAN" not in s]
    bad = [s for s in sick if ("WRITENAN" in s or "FACENAN" in s or "_SICK" in s
                               or "non-physical" in s)]
    rhs = [s for s in sick if "TRACE_RHS" in s]
    for title, group in (("zero-ghost census", zero), ("LU-SGS census", lusgs),
                         ("residual per-term census", rhs), ("sick rows", bad)):
        print(f"== {title}: {len(group)} lines")
        for line in group[: int(sys.argv[2]) if len(sys.argv) > 2 else 40]:
            print(line[:600] if "FACENAN" not in line else line[:1200])


if __name__ == "__main__":
    main(sys.argv[1])
