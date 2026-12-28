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

## Current accelerator status (2026-12-28, second round)

- **Branch**: `dev`, kept identical to `origin/dev`; working tree clean at the last handoff commit.
  On 2026-12-28 origin/master (`d9b1a5cef`, 2026-12-24 tip) was merged into `dev` (merge commit
  `896be48b3`, 1032 files, all hexin-line CI/geometry/io work). The merge touched nothing under
  `codes/accel/`, `codes/ns/`, `codes/uns/` or `ci/kunshan/`, so the accelerator numerical
  baseline is unchanged; the first post-merge rebuild on Kunshan passed. The latest numerical
  change is still the 2026-11-29 state-ownership fix (`b8c5748c7`); the 2026-12-28 diagnostic
  round that located the step-3 NaN added trace output and probe guard rails only, in one
  delivery batch with the synced docs.
  Verify the exact HEAD with `git rev-parse --short HEAD`; do not treat a SHA written here as current.
- **B.4.1 boundary residual**: L1–L3 pass on **1 zone / 1 rank**. L3 full-dev 200 steps
  (`129048798`) residual `3.2e-20`, aero `0`, all three device-path flags yes.
- **8 zone / 8 rank full-dev — step-3 NaN localized to a single root cause on 2026-12-28 (diagnostic
  round, no numerical change); fix not yet applied.** The 2026-11-29 experiments had reduced the
  failure to state ownership (the host LU-SGS update was overwritten by a device→host mirror that
  ran after it; moving it before, commit `b8c5748c7`, made aero byte-identical) but left a `-nan`
  residual from step 3. Five OpenAPI diagnostic jobs at HEAD `adcccbe96` traced it with
  non-finite/zero-state censuses (`evidence/gate/133082409`, `133084154`, `133084948`, `133085783`,
  `133087153`): everything LU-SGS reads on the host is finite except its output `dq`; the first NaN is
  written at the first cell of the **upper sweep**, on a face whose **ghost neighbour has γ = 0 and
  visl = vist = 0** (ρ = 0 on some zones), so the Roe weights and averages form `0/0` on the host.
  The zero ghosts appear between one step's boundary stage and the next step's LU-SGS: the HIP
  multi-zone path skips the host interface MPI swap (`HostInterfaceSkipped()`) but, for viscous
  cases, `ComputeSkipHostFieldPack()` still lets `DownloadInterfaceValue` scatter the never-exchanged
  receive buffer into the host interface ghosts (`inter.txt`: q/tempr/gama/visl/vist). One zone has
  no interface, which is why L1–L3 pass. Data and the per-step timeline are in Living TODO B.4.1 L4;
  the earlier stale-gradient→gamma hypothesis is falsified.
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
- **Next action (one fix, then the gate)**: make the host interface pack/unpack loops in
  `InterfaceTaskReg.cpp` obey the same skip decision as the swap (`HostInterfaceSkipped()`), so the
  host interface ghosts are left to the existing mirror chain (q via the D2H refresh, γ via
  `NsCalcGamaT(F_GHOST)`, viscosities via `CalcLaminarViscosity(F_GHOST)`). Re-run the 8-step trace
  (`TRACE_ZEROGHOST` γ0/ρ0 must be 0, no `FACENAN`), then the 20/200-step three-criteria gate and the
  CPU five-case suite. Until the residual passes, do not report the 8-zone result or an 8:1 ratio.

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
