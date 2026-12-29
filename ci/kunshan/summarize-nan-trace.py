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
  TRACE_QSUM                   per-equation sum/abs/max checksum of the owned
                               q cells after the host update (UNsUpdate.cpp)
  TRACE_ZEROGHOST              zero-state host ghosts, split boundary/interface
  Warning : non-physical state NsUpdate non-physical / non-finite report

Output is a per-(arm, step, tag, rank) census table, the cpu-vs-hip TRACE_QSUM
pairing, and every sick row.  The tool only reads; it is the quick way to see
which field first turns non-finite and where, without re-reading the two full
logs.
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
QSUM = re.compile(
    r"^(?P<arm>cpu|hip): TRACE_QSUM step=(?P<step>\d+) inner=\d+ "
    r"rank=(?P<rank>\d+) zid=\d+ nCells=\d+ (?P<fields>.*)$"
)
QSUM_FIELD = re.compile(r"eq(?P<eq>\d+)_(?P<kind>sum|abs|max)=(?P<value>\S+)")
COLUMNS = ("q", "dq", "res", "dqdx", "dqdy", "dqdz", "gama", "timestep",
           "invsr", "vissr", "impsr", "visl", "vist", "tempr", "bc_q", "bcdqdx",
           "turbq", "turbdq", "turbres", "turbdqdx", "turbimpsr")
SHOWN = ("q", "dq", "res", "dqdx", "visl", "vist", "impsr")


def parse(path):
    rows = defaultdict(dict)
    sick = []
    qsums = {}
    arms = set()
    with open(path, errors="replace") as stream:
        for line in stream:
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
            m = QSUM.match(line)
            if m:
                qsums[(m.group("arm"), int(m.group("step")), int(m.group("rank")))] = {
                    f"eq{eq}_{kind}": value
                    for eq, kind, value in QSUM_FIELD.findall(m.group("fields"))
                }
                continue
            if SICK.match(line):
                sick.append(line)
    return rows, sick, qsums, arms


def compare_qsums(qsums):
    """Pair cpu/hip TRACE_QSUM records by (step, rank).

    The C++ checksum prints round-trip decimal, so equal strings mean equal
    bits.  Returns every pair with its verdict, the first differing pair, the
    number of differing pairs per equation, and the unpaired records.
    """
    cpu = {key[1:]: fields for key, fields in qsums.items() if key[0] == "cpu"}
    hip = {key[1:]: fields for key, fields in qsums.items() if key[0] == "hip"}
    common = sorted(set(cpu) & set(hip))
    missing = ([("hip", step, rank) for step, rank in sorted(set(cpu) - set(hip))]
               + [("cpu", step, rank) for step, rank in sorted(set(hip) - set(cpu))])
    pairs = []
    first_difference = None
    equation_counts = defaultdict(int)
    for step, rank in common:
        cpu_fields, hip_fields = cpu[(step, rank)], hip[(step, rank)]
        fields = []
        magnitudes = {}
        for name in sorted(set(cpu_fields) | set(hip_fields)):
            if cpu_fields.get(name) == hip_fields.get(name):
                continue
            fields.append(name)
            try:
                magnitudes[name] = abs(
                    float(cpu_fields[name]) - float(hip_fields[name]))
            except (KeyError, TypeError, ValueError):
                magnitudes[name] = None
        for name in fields:
            equation_counts[name.split("_", 1)[0]] += 1
        pair = {
            "step": step,
            "rank": rank,
            "verdict": "same" if not fields else "DIFF",
            "fields": fields,
            "cpu": {name: cpu_fields.get(name) for name in fields},
            "hip": {name: hip_fields.get(name) for name in fields},
            "magnitudes": magnitudes,
        }
        pairs.append(pair)
        if fields and first_difference is None:
            first_difference = pair
    return {
        "pairs": pairs,
        "first_difference": first_difference,
        "equation_counts": dict(equation_counts),
        "missing": missing,
    }


def print_qsum_report(report, limit=40):
    print(f"== q checksum comparison (TRACE_QSUM, owned cells): "
          f"{len(report['pairs'])} pairs, {len(report['missing'])} unpaired")
    for pair in report["pairs"][:limit]:
        if pair["verdict"] == "same":
            print(f"QSUM step={pair['step']} rank={pair['rank']} same")
            continue
        details = []
        for name in pair["fields"]:
            magnitude = pair["magnitudes"].get(name)
            detail = (f"{name} cpu={pair['cpu'][name]} hip={pair['hip'][name]}")
            if magnitude is not None:
                detail += f" |diff|={magnitude:.6e}"
            details.append(detail)
        print(f"QSUM step={pair['step']} rank={pair['rank']} DIFF "
              + "; ".join(details))
    if report["missing"]:
        print("QSUM unpaired: " + " ".join(
            f"{arm} step={step} rank={rank}"
            for arm, step, rank in report["missing"]))
    first = report["first_difference"]
    if first:
        print(f"QSUM first difference: step={first['step']} rank={first['rank']} "
              + " ".join(first["fields"]))
    else:
        print("QSUM first difference: none (all paired checksums identical)")
    if report["equation_counts"]:
        counts = sorted(report["equation_counts"].items(),
                        key=lambda item: int(item[0][2:]))
        print("QSUM differing pairs per equation: " + " ".join(
            f"{eq}={count}" for eq, count in counts))
    print()


def main(path):
    rows, sick, qsums, arms = parse(path)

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
    print_qsum_report(compare_qsums(qsums))


if __name__ == "__main__":
    main(sys.argv[1])
