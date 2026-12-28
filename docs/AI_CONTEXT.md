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

## Current accelerator status (2026-12-28)

- **Branch**: `dev`, kept identical to `origin/dev`; working tree clean at the last handoff commit.
  On 2026-12-28 origin/master (`d9b1a5cef`, 2026-12-24 tip) was merged into `dev` (merge commit
  `896be48b3`, 1032 files, all hexin-line CI/geometry/io work). The merge touched nothing under
  `codes/accel/`, `codes/ns/`, `codes/uns/` or `ci/kunshan/`, so the accelerator numerical
  baseline is unchanged; the next cluster run rebuilds from the merged HEAD. The 2026-11-29
  investigation remains the latest cluster work, committed as two slices: the state-ownership fix
  (`b8c5748c7`) and the synced docs (`29ee00237`).
  Verify the exact HEAD with `git rev-parse --short HEAD`; do not treat a SHA written here as current.
- **B.4.1 boundary residual**: L1–L3 pass on **1 zone / 1 rank**. L3 full-dev 200 steps
  (`129048798`) residual `3.2e-20`, aero `0`, all three device-path flags yes.
- **8 zone / 8 rank full-dev — unsolved, now localized to state ownership, not gradient numerics**:
  the original bisection (`129082789` full host pass / `129083701` device-flux-only pass /
  `129056842` both-on fail) pointed at the device gradient chain, but six 2026-11-29 cluster
  experiments falsified the gradient/mirror/dq hypotheses and found the real failure mode:
  the HIP residual **freezes from step 3** (`state_update=0`) because the host LU-SGS update is
  overwritten by a device→host mirror refresh that runs *after* it. Moving that refresh before
  the update (job `129295049`) made **aero byte-identical (`3.89e-2 fail` → `0.0 PASS`)** and
  residual `1.4e-4` → `2.09e-10`, but step 3 now turns `-nan`. A follow-up gradient-download
  change (`129295463`) did not change the result. **Do not report an 8:1 speedup until residual
  passes.** Full detail and every job id: Living TODO B.4.1 L4; handoff §4/§5.
- **Performance caliber**: the 1-zone `2.42×` is 1 core vs 1 DCU and is **not comparable** with
  the 18.5× inviscid 8:1 figure. LU-SGS is the largest HIP-side stage (~53%) and remains host code;
  the device-port decision is tracked as `B.5.1` in the Living TODO (old `B.4.4` was a numbering
  error — `B.4.x` means SA turbulence in the phase plan).
- **Verification principle (hard rule)**: numerical/backend claims are validated **only on the
  Kunshan DCU cluster** via the `scnet-hpc` skill, never by local CPU builds. The local checkout
  is CPU-only (`ONEFLOW_ENABLE_HIP=OFF`, no MPI headers, CGNS build broken); local tests are
  useful for policy/contract checks but are not gate evidence. OpenAPI is the default submit
  backend (verified working 2026-12-28); SSH (`kseshell`/`zzeshell`) is the interactive fallback
  but is currently unavailable — the 2026-11-27 keys expired **2026-12-27** and this machine has
  no SSH config for them. Read logs via OpenAPI `logs --path`, or reinstall keys first (handoff §1).
- **Next action**: locate the step-3 NaN before touching code again. Extend `ONEFLOW_TRACE_POINTS`
  (`UNsUpdate.cpp`) to print `q`/`dq`/`gama`/`timestep` at the failing step — the existing trace
  branch is gated to `outerSteps <= 2` and cannot see the failure, which starts at step 3 — or
  make the non-physical branch in `NsUpdate::CalcFlowField()` report cell/field/value (today it
  dumps a fixed probe and silently applies `SolutionFix()`). The earlier stale-gradient/gamma
  hypothesis does not match the current code (`NsCalcGamaT` uses constant `gama_ref`, not `dqdx`);
  let the trace data decide. Then fix the single identified cause and re-run the 8-zone gate to a
  numeric pass.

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
