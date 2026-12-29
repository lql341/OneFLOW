<!-- Navigation aid and current status. Detailed history lives in the evidence
     directories and in git; do not accumulate day-by-day slice diaries here.
     Rewritten 2026-11-28 to remove ~2000 lines of historical slice records. -->

# AI Context

## Start here

This repository carries **two independent mainlines**. Decide which one a request targets first.

| Mainline | Entry | Branch |
|---|---|---|
| Runtime / case-configuration refactor (R1) | [runtime architecture](source/runtime_architecture.rst) + [runtime roadmap](plans/runtime-refactoring-roadmap.md) | `hexin` |
| **DCU accelerator mainline (3D Euler device residency)** | [development plan](plans/oneflow-development-plan.md) + [Living TODO](plans/oneflow-development-todo.md) | `dev`; `master` kept identical to upstream |

**Accelerator objective: accelerate while preserving correctness.** Establish the numerical,
physical and state/communication contracts, pass the applicable correctness gates, then
demonstrate reproducible end-to-end speedup on a comparable basis. Task ordering and timing
targets are subordinate to this objective; see the development plan §0.

Reading order for an accelerator task:
1. `AGENTS.md` — branch model, gate order, measurement discipline, workspace rules.
2. `docs/plans/oneflow-development-todo.md` — the living handoff: current status, active slice, evidence.
3. `docs/handoff/oneflow-current-handoff.md` — fixed paths/constants (§1–§3), task pointer (§4), traps (§5).
4. `docs/DEVELOPMENT_PRINCIPLES.md` — durable engineering rules and regression lessons.
5. The relevant architecture page, roadmap, focused tests and CI evidence for the exact commit.

Do not start by reading the whole repository, and do not trust a handoff note over the current
source and tests. A plan describes intent, not proof that a feature or test exists.

## Current accelerator status (2026-12-29, fourth round)

- **Branch**: `dev`, kept identical to `origin/dev`; working tree clean at the last handoff commit.
  On 2026-12-28 origin/master (`d9b1a5cef`, 2026-12-24 tip) was merged into `dev` (merge commit
  `896be48b3`, 1032 files, all hexin-line CI/geometry/io work). The merge touched nothing under
  `codes/accel/`, `codes/ns/`, `codes/uns/` or `ci/kunshan/`, so the accelerator numerical
  baseline is unchanged; the first post-merge rebuild on Kunshan passed. The 2026-12-28 diagnostic
  round that located the step-3 NaN (`a2ef4ccd8`) added trace output and probe guard rails only;
  the following F2 fix (`InterfaceTask.cpp::HostInterfaceSkipped()`, one predicate) is the latest
  numerical change and is committed with the docs that record its 8-step evidence and the still
  open residual deviation. On 2026-12-29 the designed discriminator for that deviation was executed
  (job `133159661`, HEAD `f9956f68c` + a read-only `TRACE_QSUM` checksum): the answer is
  **different**, see the B.4.1 bullet below.
  Verify the exact HEAD with `git rev-parse --short HEAD`; do not treat a SHA written here as current.
- **B.4.1 boundary residual**: L1–L3 pass on **1 zone / 1 rank**. L3 full-dev 200 steps
  (`129048798`) residual `3.2e-20`, aero `0`, all three device-path flags yes.
- **8 zone / 8 rank full-dev — step-3 NaN fixed on 2026-12-28 (F2); the residual gate still fails at
  1.4x the tolerance because of a second, independent deviation.** The diagnostic round (jobs
  `133082409`..`133087153`, commit `a2ef4ccd8`) traced the `-nan` to zero-state host interface ghosts:
  the HIP multi-zone path skipped the host interface MPI swap (`HostInterfaceSkipped()`) for a viscous
  case too, while the per-field download still unpacked the never-exchanged receive buffer into the
  interface ghosts (q/tempr/gama/visl/vist), and the host LU-SGS upper sweep turned gamma = 0 / rho = 0
  into `0/0`. The fix makes `HostInterfaceSkipped()` true only when the device owns every halo
  (`HipDeviceGradientInterfaceEnabled`); a viscous case keeps the full host exchange. Verified at 8 steps
  (jobs `133090982` for the discarded variant F1, `133092223` for F2): zero-state ghosts 0, no NaN, aero
  `0`, device path usable, residual `1.406e-12` vs the `1e-12` gate. Both variants show the same residual
  curve, so what remains is independent of ghost ownership. The 2026-12-29 discriminator (job
  `133159661`, stash tree `40d30556`) answered the designed question: **the two arms' q after the
  step-1 host update already differ** — per-equation `sum/abs/max` checksums over owned cells
  (serial host reduction, no D2H, identical code path) differ on **8/8 ranks at step 1**, first
  visible in eq3 (w-momentum) on every rank, with eq0/eq2/eq4 joining on ranks 0/1 (and rank 7
  max-only) at ~1e-15 relative; block LU-SGS then couples eq3 into all dq components. Free probe
  rows from the same job localize the entry point: step-1 `timestep` is bitwise identical, while
  `TRACE_RHS AFTER_INV` already differs at the probe cell on 8/8 ranks, `AFTER_VIS` adds differing
  equations and `AFTER_SRC` ≈ `AFTER_VIS`; res.dat shows only res4 differing at step 1 (8.738e-14,
  res1/2/5 bitwise equal) before res2/res5 drift linearly. One zone stays bitwise clean
  (`3.2e-20`), so the deviation is partition-path-specific, roundoff-scale, and enters at or before
  the inviscid residual term (device gradient or device inviscid flux). **Do not report the
  8-zone result or an 8:1 ratio.** Note: `TRACE_QSUM` lines live in `xb/cpu.log`/`xb/hip.log`, not
  in `trace-lines.txt` (the cluster script's grep whitelist predates the marker).
- **Merge side effects measured on the first post-merge rebuild**: the full build passes; the CPU
  oracle's 8-zone residual differs from the 2026-11-29 run at ~1e-10 relative (geometry/CMake from
  master). Within-job two-arm gates are unaffected; do not compare residual digits across the merge.
- **Performance caliber**: the 1-zone `2.42×` is 1 core vs 1 DCU and is **not comparable** with the
  18.5× inviscid 8:1 figure. LU-SGS is the largest HIP-side stage (~53%) and remains host code;
  the device-port decision is tracked as `B.5.1` in the Living TODO (old `B.4.4` was a numbering
  error — `B.4.x` means SA turbulence in the phase plan).
- **Verification principle (hard rule)**: numerical/backend claims are validated **only on the
  Kunshan DCU cluster** via the `scnet-hpc` skill, never by local CPU builds. The local checkout
  is CPU-only (`ONEFLOW_ENABLE_HIP=OFF`, no MPI headers, CGNS build broken); local tests are
  useful for policy/contract checks but are not gate evidence. OpenAPI is the default submit
  backend (verified working 2026-12-28); SSH (`kseshell`/`zzeshell`) is the interactive fallback
  but is currently unavailable — the 2026-11-27 keys expired **2026-12-27** and this machine has
  no SSH config for them. Read logs via OpenAPI `logs --path`, or reinstall keys first (handoff §1).
- **Next action (bisect the step-1 residual difference by cell neighborhood, then fix one place,
  then the gate)**: extend the checksum technique from `TRACE_QSUM` to the residual terms and
  gradient fields at step 1 — per-equation `sum/abs/max` of `res` at the `TRACE_RHS`
  `AFTER_INV`/`AFTER_VIS` points and of `dqdx`/`dqdy`/`dqdz`, each reduced separately for interior
  cells, interface-adjacent owned cells, and boundary-adjacent owned cells — and rerun the 8-step
  trace job. Interface-concentrated differences point at the ghost gradient/flux path; uniform
  differences point at device-vs-host arithmetic order (which contradicts the bitwise-clean 1-zone
  run and needs an input-level re-check). Do not use `ONEFLOW_UNS_STAGE_TRACE_FILE` for the HIP arm
  (its extra D2H mirror refresh can recreate the pre-`b8c5748c7` host overwrite). After the fix:
  `of-nanfix-gate.slurm` 200-step three-criteria gate, then the CPU five-case suite and the HIP
  contract test; only then update the 8-zone conclusion.

## R1 status (hexin)

R1 case configuration and lifecycle work lives on `hexin`; see
[routing and evidence in the runtime roadmap](plans/runtime-refactoring-roadmap.md). This page no
longer tracks its per-slice state — consult that roadmap and the exact-commit CI evidence.

## Repository constraints

- Repository: [`eric2003/OneFLOW`](https://github.com/eric2003/OneFLOW); fork `lql341/OneFLOW` as `origin`.
- Keep changes merge-compatible; do not push work to `master` without an explicit PR authorization.
- Prefer small, evidence-backed changes; trace call paths and state/resource ownership before changing interfaces.
- Keep C++ source files ASCII-only. Never claim a test or CI result without evidence for the exact revision.
- Distinguish implemented, partial, planned and unverified work in all docs.

## Fixed cluster facts (see handoff §1–§3 for the full tables)

- Access: `scnet-hpc` skill; OpenAPI is the default submit backend (verified 2026-12-28), SSH
  (`kseshell`, `zzeshell`) the interactive fallback. The 2026-11-27 SSH keys expired
  **2026-12-27** and are not installed in the current environment; reinstall before using SSH.
- Workspace: `$HOME/oneflow/` with fixed `src/ build/app/ fixtures/ evidence/ snapshots/ scripts/ logs/`.
- Source transfer: `git archive` → upload to `snapshots/` → job unpacks to `src/OneFLOW`.
- Gates: the Kunshan scripts in `ci/kunshan/`; run the CPU five-case suite and the HIP contract
  test before claiming a numerical-kernel change validated.

## Status vocabulary

Use these labels consistently: **Verified** (named test/CI evidence), **Implemented, unverified**
(code exists, no required evidence), **Partial** (acceptance criterion open), **Planned**,
**Blocked** (named missing capability), **Deferred** (postponed with reason).
