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

## Current accelerator status (2026-12-30, sixth round)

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
  On 2026-12-29 the user re-prioritized the mainline: **the core problem is that the 3D HIP
  arm is too slow**, so the accelerator work switched from localizing that roundoff deviation
  to **B.5 performance: device-porting LU-SGS (~53% of HIP time) and the viscous residual
  (~19.5%) together**. The 8-zone correctness gate stays open and must pass before any final
  accelerator claim; performance development uses the bitwise-clean 1-zone baseline first and
  measures both the 1-zone and 8-zone calibers.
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
  18.5× inviscid 8:1 figure. LU-SGS was the largest HIP-side stage (~53%) as host code; its
  device port is `B.5.1` in the Living TODO (done 2026-12-30; old `B.4.4` was a numbering
  error — `B.4.x` means SA turbulence in the phase plan).
- **Verification principle (hard rule)**: numerical/backend claims are validated **only on the
  Kunshan DCU cluster** via the `scnet-hpc` skill, never by local CPU builds. The local checkout
  is CPU-only (`ONEFLOW_ENABLE_HIP=OFF`, no MPI headers, CGNS build broken); local tests are
  useful for policy/contract checks but are not gate evidence. OpenAPI is the default submit
  backend (verified working 2026-12-28); SSH (`kseshell`/`zzeshell`) is the interactive fallback
  but is currently unavailable — the 2026-11-27 keys expired **2026-12-27** and this machine has
  no SSH config for them. Read logs via OpenAPI `logs --path`, or reinstall keys first (handoff §1).
- **Deprioritized follow-up (8-zone roundoff deviation)**: bisect the step-1 residual difference
  by cell neighborhood (per-region checksums of `res`/gradients at the `TRACE_RHS` points);
  the full design stays in the Living TODO status block. Do not use
  `ONEFLOW_UNS_STAGE_TRACE_FILE` for the HIP arm (its extra D2H mirror refresh can recreate the
  pre-`b8c5748c7` host overwrite).
- **B.5 probe round (2026-12-29, jobs `133175342` selfcheck / `133177700` consume)**: the
  existing-but-not-whitelisted `ONEFLOW_ENABLE_UNS_HIP_VISFLUX` device face loop is **bitwise
  identical** to the host viscous flux on the 8-zone flagship (64/64 selfcheck summaries,
  `differing_faces=0`, `worst_rel=0`; consuming the device result leaves every gate verdict and
  res.dat byte-identical) and cuts `rhs_viscous` ~5.9x. The LU-SGS dependency census measured
  **96-116 levels per 36,864-cell rank per direction** (median 200-390 cells/level), so the
  per-level device sweep is a GO: ~1.8k launches/step is negligible against the measured
  782/791 ms/step host sweeps. Two landmines found: `UTurbLusgs::SweepHip` is dead code in
  production (`turblu.numberOfSweeps` is never assigned, so the `!= 1` guard always declines;
  the real sweep count is `SweepState::nSweeps`), and `calc_time_step` still runs on the host
  task path (~151 ms/step). `codes/uns/include/SweepLevelSchedule.h` now holds the shared
  CSR + levelization used by the census and the upcoming NS device sweep.
- **2026-12-31 afternoon (B.5 continued)**: (a) `calc_time_step` device port
  (`ONEFLOW_ENABLE_UNS_HIP_TIME_STEP_LUSGS`, 480/480 bitwise, 151 -> 7.8 ms/step at the
  unoptimized host build) and (b) the LU-SGS flow-field update device port
  (`ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS`, `FlowFieldUpdateKernel` transcribing
  `NsUpdate::CalcFlowField`; 160/160 bitwise, res.dat byte-identical when consumed,
  42 -> 1.55 ms/step). Both stay explicit opt-ins until the standard ladder passes.
  (c) **Root cause of the "slow CPU arm": the workspace build compiled all host code
  without `-O`** (`build-accel.sh` never set `CMAKE_BUILD_TYPE`; only the HIP flags carried
  `-O3`). With `--build-type Release` (new option) both arms' res.dat are byte-identical
  to the -O0 build and every device selfcheck stays at `worst_rel=0`, while the CPU 8-core
  host stages run ~11x faster. **Every CPU baseline and CPU/GPU ratio quoted before this
  date (8-core 2501 ms/step, the 8/16/32/64/128-core ladder, the 96-core crossover,
  5.6x for 8 cores vs 1 DCU) is void.** Release-basis ladder (job `133413563`, 4 nodes /
  128 logical cores, 100 steps per rung, one zone per rank, build flags
  recorded): CPU 8/16/32/64/128 cores = 555 / 335 / 208 / 130 / 79 ms/step; HIP
  8 ranks on 1 DCU = 108 ms/step. The 8-core-vs-1-DCU ratio is **5.1x** and
  one DCU is worth **~90-110 logical CPU cores**. Compute excluding the
  boundary stage scales linearly from 16 cores up (2.00x / 2.07x / 1.99x per
  doubling); only 8->16 is sublinear (1.26x, per-cell costs of the residual
  and LU-SGS stages rise once 16 ranks share a node and then stay flat).
  **The "zone 3 straggler" is attributed (evening, jobs `133422934` to
  `133424950`)**: the CPU arm's boundary cost is a partition- and
  optimization-independent **~0.97 s/step** that lives entirely in
  `NsBcSolver::FarFieldBc` - every far-field face costs 161 us while
  wall/symmetry/outflow faces cost ~50 ns, and the 6,144 far-field faces sit
  exactly in zones 2/3/4/5, which is why those four ranks looked slow and the
  other four waited in `interface_host_mpi` (per-rank sums 967-976 ms/step at
  every rung; 1 zone: 965 ms/step at -O0, 1,018 at Release). The actual call
  is `pow(1 + 2^-52, 2.5 + 1 ulp)` (free stream to the last bit) and **glibc
  2.17 on Kunshan (CentOS 7.6) takes ~153 us per such call** (its critical
  region multi-precision path); `pow(1 + 1e-9, 2.5)` costs 63 ns in the same
  environment, glibc >= 2.28 has no slow path, and the host FP control state
  (MXCSR / FTZ / DAZ / `hipInit`) was excluded by switching it inside the
  running process. So this is a **platform libm artifact, not a solver
  algorithm problem**; the HIP arm is unaffected (device boundary, 1.6
  ms/step). Removing it changes the host oracle's floating-point path and
  needs explicit review; until then every CPU number is quoted with the
  artifact (8-core CPU: 555 ms/step with it, ~261 without; one DCU ~90-110
  cores with it, ~35-45 without). A/B on the real stream (paired-ab `133426004`,
  per-step probe `133426565`): the slow argument persists for at least 100
  steps (153-158 us every block); `x*x*sqrt(x)` differs from `pow` by 1 ulp on
  100% of the far-field calls, `exp(y*log(x))` is bitwise identical (100
  residual rows identical) but glibc 2.17's `exp` has its own slow path at
  29 us per call, so the 8-zone/8-core CPU arm goes 55 s -> 32.7 s per 100
  steps (1.68x) and would reach ~26.5 s (~2.1x) only with a pow that has no
  slow path (modern libm; projection from the measured 265 ms/step balanced
  compute, not measured). Form change tried (gate `133428382`, snapshot
  tree `157a83d2`, Release, host+device): `x*x*sqrt(x)` for the viscous far
  field too removes the artifact (8-core CPU 555 -> 290 ms/step, 1.91x, 8
  cores vs one DCU 5.1x -> 2.7x; HIP unchanged); in-place selfchecks clean,
  cross-backend residual still 2.202286e-20; m6wing res/turbres/aero bitwise
  identical to the old form over 20/100/200 steps, restart state differs
  only in far-field ghost values (1 ulp) and numerically-zero w-momentum
  words (<= 4.4e-16); CPU five-case normal 5/5 but strict 4/5:
  `plateuns2dslau2_34950_35000` 0.0 -> 1.437e-15 because its energy
  residual sits at the rounding-noise floor. Decision pending (Blocked, user
  review): adopt + regenerate that baseline, revert to pow, or vendor a
  correctly-rounded pow. The source change is uncommitted in the working
  tree (local ref `ffpow-form`). The merged max-over-ranks stage table had
  made it look like a single slow zone - attribution needs the per-rank
  tables. HIP rungs with >=16 ranks per card (730-1,026 s per 100 steps) are
  contention data, not multi-card results; Release-basis 8-ranks-per-card
  multi-card numbers are still unmeasured.
- **Whitelist ladder for the LU-SGS time-step and flow-field update device
  paths complete (2026-12-31 evening, job `133420348`, script `of-wlgate.sh`,
  Release build, HIP arm without any explicit enable switch)**: all four
  legs pass, and both names are now in the `HipProductionPolicy.h` production
  list (backend=HIP enables them, explicit =0 restores the host walk). The
  8-zone in-place selfchecks are bitwise identical (UPDATE 160/160, LU-SGS
  320/320, time step 480/480, viscous 160 PASS / 0 FAIL, all
  `differing=0 worst_rel=0`, no hook declines); the 1-zone 200-step full-dev
  gate passes with residual 2.202286e-20 (bit-for-bit the 2026-12-30
  whitelist value, so the two new stages do not change the result), aero 0,
  device path usable, wall 772.71 s CPU vs 183.78 s HIP = **4.2x for one core
  vs one DCU** (stage level: residual 1681 -> 459 ms/step, LU-SGS sweeps
  1019 -> 426, time step 90 -> 8.1, update 22 -> 6.4, boundary 1018 -> 27);
  the CPU five-case suite passes normal 5/5 and strict 5/5; the HIP contract
  test passes (preflight/config/build/test all 0, 15 tests). Known
  non-criterion: the binary restart (`flow` row) has been
  `binary_byte_diff` between the arms since the first whitelist gate
  (`133286598`) - the HIP device-authoritative restart dump rebuilds the
  history levels while the CPU keeps them (level1, the restart point,
  agrees to machine precision; see the residency design page). Node
  topology measured on
  b13r2n04: Hygon C86 7185, 32 cores per node, no SMT, one socket, four NUMA
  nodes - the ladder's "cores" are physical cores.
- **Next action (performance mainline, in order)**: (1) cut the LU-SGS
  launch/staging cost (~110 tiny level launches per sweep per rank; two
  sweeps = 57 ms/step at 8 zones, the largest HIP stage, and 426 ms/step at
  one zone against the CPU's 1,019) and the viscous stage's host overhead
  (`rhs_viscous` ~30 ms/step: host temperature gradient, flux download and
  assembly); (2) measure the Release-basis multi-card ladder at 8 ranks per
  card; (3) decide whether to remove the glibc 2.17 `pow` artifact from the
  CPU baseline (vendor a correctly rounded pow, a newer-glibc container, or a
  reviewed rewrite of the far-field arithmetic) - it changes the host
  oracle's floating-point path and needs explicit review; (4) bisect the
  8-zone roundoff deviation (design kept in the Living TODO).
  The SA sweep guard fix is deferred: the LU-SGS task chain has no `SOL_TURB`, so the SA
  device sweep has no production consumer.
- **NS LU-SGS device sweep (2026-12-30, jobs `133276462`/`133277039`)**: built per the plan
  above — `NsLusgsSweepView` + `LusgsSweepLevelKernel` (term-for-term host transcription) +
  `HipFluxBackend::CalcLusgsSweep` + `UNsLusgs::SweepHip` behind the explicit
  `ONEFLOW_ENABLE_UNS_HIP_LUSGS`, with an in-place sweep selfcheck that reruns the extracted
  host walk on the same inputs. **The kernel is bitwise identical to the host sweep on the
  8-zone flagship** (128/128 selfcheck summaries, `differing=0`, `worst_rel=0`), and consuming
  the device result leaves every gate verdict and res.dat byte-identical. Measured over 8 steps:
  the sweeps drop 780.7 -> 200.7 ms/step (~3.9x, a conservative lower bound — the per-call
  staging, the per-direction level re-upload and the device-wide sync across 8 ranks are all
  unoptimized), and the HIP arm's top level reaches ~576 ms/step vs the CPU arm's ~2641 (~4.6x).
  Build lesson: a forward-declared nested struct held by unique_ptr in a header class makes
  GCC 16 instantiate the deleter in every including TU; since `DeviceBuffer` is already
  complete in `HipFluxBackend.h`, the storage is defined by value there.
- **Whitelist ladder complete (2026-12-30)**: the two device paths passed the standard
  ladder and are now in the `HipProductionPolicy.h` production list (backend=HIP enables
  them, explicit =0 still disables, the per-hook guards keep declining out-of-scope
  configurations): the 1-zone 200-step full-dev gate passed with both consumed
  (`133286598`: residual 2.202286e-20, aero 0, device path usable, no hook declines; the
  sweeps drop ~2.9x and rhs_viscous ~6.8x in the same-job stage table), the CPU five-case
  suite passed normal 5/5 and strict 5/5 (`133309028`), and the HIP contract test passed
  (`133319666`, run from a fresh tarball extraction). Two new open items: the 1-zone CPU
  arm ran ~4.4x slower than the 2026-11-29 baseline (~31.5 vs 7.2 s/step, consistent
  per-cell on the 8-zone arm too) — resolved 2026-12-31 as the unoptimized host build
  (see the afternoon bullet above; the stage-level 2.9x/6.8x are same-job and solid); and
  the ParaStor sync swap leaves freshly-moved
  files intermittently ENOENT on some compute nodes (workaround: run directly-executed
  scripts from a fresh extraction, or keep all work in the sync job).
- **32-core vs 1-DCU measured (2026-12-31, job `133385503`; -O0 host build, so
  every number below is void - kept only for the method)**: the cluster QOS enforces
  cpu:dcu <= 8:1 (9 CPUs + 1 DCU is rejected at submission), so the job requested 32
  CPUs + 4 DCUs and pinned every HIP rank to one device via HIP_VISIBLE_DEVICES=0; the
  32-zone fixture was generated and verified in-job (MULTIZONE_FIXTURE_PASS). Result
  over 20 steps on one node: CPU 32 cores 21,329 ms vs HIP 32-ranks-on-one-DCU 19,094
  ms (~1.12x, both arms on a slow node - correcting the CPU arm's ~2.8x anomaly, the
  CPU side would win by ~2.5x). The CPU arm scales 8->32 cores at only 2.33x
  (sublinear), and the HIP arm gets 2.1x SLOWER at 32 ranks on one device
  (gradient_mirror 38 -> 4,330 ms, calc_boundary 76 -> 4,894 ms). Conclusion: one DCU
  is matched to 8 cores by design; 32 cores belong to 4 DCUs (Phase D multi-DCU work,
  not started).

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
