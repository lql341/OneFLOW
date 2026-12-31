# OneFLOW Development Principles

These principles are the repository's durable engineering defaults. They are intended
to prevent previously solved defects from being reintroduced during new features,
refactoring, test maintenance, or AI-assisted development.

They are defaults, not excuses to ignore a concrete requirement. If a change must
deviate, explain why, keep the exception narrow, and add evidence for the behavior.

## 1. Preserve solved knowledge

- Before changing a subsystem, inspect its existing helpers, tests, architecture notes,
  and known regression history. Do not implement a second local solution before checking
  whether the repository already has a shared one.
- A bug fix is not complete when the immediate symptom disappears. Identify the underlying
  contract and add a regression test at the narrowest useful boundary.
- When a fix reveals a reusable lesson, update this document or the owning architecture
  page in the same logical change. Record the symptom, root cause, durable rule, and
  regression test. Do not rely on chat history or a commit message as the only record.
- When a workflow graph is built from declarative case definitions, post-run reporting and artifact-lineage collection must consume that same canonical definition list (or the typed plan). Keep report aggregation in a focused helper so the reporting contract can be tested independently of process execution.
- Prefer updating an existing authoritative document over creating overlapping notes.
  Keep chronological handoff notes concise; do not turn them into the only place where
  permanent rules live.

### Turn solved workflows into deterministic software

- Once a workflow, rule, or integration pattern has been understood and repeated, make
  that knowledge executable: encode it in schemas, declarative configuration, stable
  interfaces, runtime discovery, generators, validators, and regression tests.
- Do not make routine development depend on an AI agent or a human repeatedly scanning
  source files, rediscovering conventions, interpreting prose contracts, or manually
  registering the same capability in multiple layers. Those are deterministic software
  responsibilities once the rules are known.
- Prefer **declaration of differences, automatic derivation of common behavior**. A new
  case should supply only its domain-specific parameters and genuinely new algorithmic
  behavior. The runtime should derive supported implementations, execution routes,
  catalog entries, GUI choices, and standard verification from shared metadata and
  capabilities wherever those concepts are already supported.
- Keep one authoritative definition for each fact. Avoid maintaining parallel hand-written
  lists of cases, routes, implementations, or test registrations when they can be
  discovered or generated reliably from that definition.
- When an existing framework cannot express a genuinely new requirement, evolve the
  shared framework once. After the extension is established, add deterministic tests and
  tooling so later instances do not require rediscovery or another bespoke integration.
- Measure architectural progress by the declining marginal effort of adding the next
  similar feature—not by the number of abstractions, files, or lines added. A useful
  regression check is whether a new instance in an already-supported family can be
  introduced without editing shared runners, CLIs, catalogs, GUI registration, CI
  workflows, or duplicate test scaffolding.

### Optional dependency boundaries

- A disabled optional dependency must be absent from the compile interface, not merely
  absent from the final link. Do not expose its vendor types, constants, headers, or
  implementation-only translation units to targets configured without that dependency.
- Keep dependency-specific adapters and serializers behind the owning build option.
  Where a public workflow entry point must remain linkable, provide an explicit
  unavailable-capability implementation that fails with a clear diagnostic rather than
  compiling a partial path or silently substituting values.
- Add a CPU-only build/test configuration that exercises the disabled branch. A successful
  configure step alone does not prove that optional dependency isolation is correct.
- If core topology must retain external-format numeric IDs for compatibility, keep those IDs
  in a project-owned enum/adapter; do not require the external library merely to compile
  topology algorithms that do not perform I/O.
- Apply optional-source filtering to every target that discovers the source tree,
  including production object libraries and test-only libraries. Excluding a file
  from a test target does not exclude it from the application target.
- When a public function has a real implementation and an unavailable-capability
  implementation, make the source selection mutually exclusive in every target.
  Verify both the compile boundary and the final link; otherwise the fallback can
  collide with the real implementation or remain absent from the application.
- Keep legacy dispatch entries available when useful, but isolate optional headers
  and give disabled entries an explicit diagnostic implementation. This preserves
  dispatch behavior without leaking vendor types into the disabled build.

## 2. Keep the source tree clean and read-only during execution

- Treat checked-in source and case-definition directories as immutable inputs during
  builds, tests, GUI operations, and runtime execution.
- Put generated meshes, logs, reports, temporary files, caches, and run results in an
  explicit build or user workspace. On Windows, the normal user workspace is under
  `%USERPROFILE%\\.oneflow`; on other platforms, use an appropriate user data/cache
  location or a caller-supplied workspace.
- Use the platform's normal temporary-directory facility (for example Python
  `tempfile.TemporaryDirectory()`) for disposable data. Never move temporary data into
  the repository merely to keep it on the same drive as a source path.
- Do not assume a temporary directory and the repository are on the same filesystem or
  drive. If a tool requires same-filesystem staging, create the staging directory under
  the designated external workspace or destination filesystem, and document that
  requirement. Do not silently fall back to writing in the source tree.
- Tests must create and clean their own temporary workspaces. A test must not depend on
  stale output from a previous run.

## 3. Use portable path semantics

- Prefer cross-platform standard-library path APIs (`pathlib`, `os.path`, and
  `tempfile`) over platform-specific path manipulation.
- Do not compare paths as raw strings, use string-prefix checks for containment, or
  assume that `.resolve()` makes two aliases textually identical.
- When both paths are expected to exist and the question is whether they identify the
  same filesystem object, use `os.path.samefile(a, b)`. This handles filesystem aliases
  such as Windows 8.3 short names and symbolic links where supported.
- For normalized path policy, containment, and paths that may not yet exist, use the
  established path utility in the owning layer (currently
  `tools/oneflow_gui/path_utils.py` for Workbench/project operations). Reuse its
  `paths_equal`, `is_path_within`, and `relative_path_within` semantics instead of
  reimplementing them.
- Do not make core grid/runtime code depend on a GUI package just to reuse a helper.
  Keep utilities in the layer that owns the behavior; move one to a neutral shared
  package only when multiple independent layers genuinely need the same contract and
  the dependency direction remains valid.
- Isolate unavoidable platform-specific code behind a small, tested compatibility
  function. Do not scatter Windows API calls or OS-specific branches through business
  logic.

### Path regression to remember

Cross-platform CI has exposed two forms of this same mistake: Windows may report
the same directory through an 8.3 short-name alias (for example, `RUNNER~1` versus
`runneradmin`), while macOS may expose a temporary directory through `/var` or
`/private/var`. These spellings can identify the same filesystem object. Direct
`Path` equality, string equality, and normalization alone are not substitutes for
filesystem identity. When both paths exist, compare them with `os.path.samefile`
(or `Path.samefile`). Preserve the distinction: path spelling, normalized path policy,
containment, and filesystem identity are different questions. The shared
`tools/oneflow_gui/path_utils.py` tests also cover Windows 8.3 aliases and paths whose
final descendants do not yet exist.

A documentation-root rename (the historical `doc` directory became `docs`) once changed
the visible file links but left the directory-level path in the site-publish workflow as
a `cd` into the old name. The deploy job failed before Sphinx ran, and nothing else
noticed.
Directory-level paths live in more places than file-level links: CI `cd`/`sphinx-build`
arguments, Read the Docs configuration, the docs `Makefile`, and contract JSON that
declares documentation paths. When a directory moves, fix all of them in one change and
run `scripts/check-doc-paths.py`; it flags both a surviving reference to the old root and
a reference that does not resolve. A link that only fails at read time is not covered by
a build-only check.

## 4. Verify text and serialization boundaries

- Distinguish an actual control character from its escaped textual spelling. For
  example, Python `"\n"` is a line-feed, while `"\\n"` is the two visible
  characters backslash and `n`. When joining display lines, use the actual newline
  delimiter unless the output format explicitly requires escaped text.
- Check the final representation at the consumer boundary: plain-text widgets,
  Markdown renderers, HTML views, JSON/YAML serializers, terminal output, and log
  viewers do not interpret escape sequences in the same way. Do not assume that
  syntactically valid source produces readable rendered output.
- For multiline UI or report content, inspect section boundaries, blank lines,
  indentation, headings, and list markers. Choose a widget appropriate to the
  intended format (plain text versus rich text) rather than relying on accidental
  rendering behavior.
- Add a regression assertion against the actual displayed/exported value. For a
  newline contract, assert that expected sections are separated by real newline
  characters and that unintended literal escape sequences are absent.
- During review, inspect string escaping at both the source-code and rendered-output
  levels, especially when code is generated, templated, serialized, or edited through
  JSON/API payloads.

### Text-formatting regression to remember

The Geometry Library details were joined with the two-character literal `\\n`
instead of a real line-feed. The dialog therefore displayed visible escape sequences
and collapsed the intended multiline structure. The fix uses a real newline delimiter;
the GUI test checks both the expected newline boundary and absence of the literal
`\\nDefinition` sequence. Preserve this distinction whenever text crosses a
serialization or UI-rendering boundary.

## 5. Respect module ownership and dependency direction

- Trace the real entry point, callers, ownership, and cleanup path before changing an
  interface.
- Keep the C++ runtime independent of Python and the Workbench. Python may orchestrate
  the runtime, but must not become a hidden runtime dependency or duplicate numerical
  implementation.
- Keep GUI presentation separate from domain logic. Prefer Qt-independent services and
  data models where practical.
- Reuse an existing abstraction when its contract fits. Add a new shared abstraction only
  when at least two real consumers need the same stable behavior; avoid speculative
  frameworks and duplicate helpers.
- Keep platform-specific behavior at a narrow boundary and expose portable semantics to
  callers.
- Keep macOS CI at full functional parity with Ubuntu CI: the default build/install,
  CTest, Python tool suites, OneFLOW regression tests, pinned native-tool integration
  checks, evidence artifacts, and opt-in extended mesh-validation jobs must all have
  corresponding macOS coverage. Preserve the same enabled MPI, CGNS, and METIS feature
  set. Only adapt the compiler, package manager, executable/library paths, and genuinely
  platform-specific runtime details; a GUI-only macOS workflow is not a substitute for
  the full cross-platform validation graph.

### Optional dependency types must not leak into disabled builds

A public header may expose data that is also used by a backend-independent path,
but it must not name a third-party type when that optional dependency is disabled.
Use a project-owned index type that aliases the dependency type when enabled and
has a documented backend-independent representation otherwise. Guard backend-only
includes and calls with the same build definition. The disabled configuration must
compile without relying on an accidentally installed SDK/header.

Guard: the macOS CPU-only GeometryCore build compiles with
`METIS_ENABLE=OFF`; keep that build in the cross-platform CI matrix and ensure
structured partition data remains available without METIS.

## 6. Keep examples and tests honest

- Each example should demonstrate one clearly named concept at an appropriate level of
  complexity. Do not label a multi-cell or multi-feature example as a single-cell case.
- Add complexity progressively. A more complicated topology, boundary arrangement, or
  physical model should be a separate example with a name that states what it exercises.
- A passing process exit code is not automatically proof that outputs, mesh topology,
  numerical values, or physical behavior are correct. Assert the actual contract.
- Keep the repository's C++ `tests/` tree C++-only. Place Python tests in their
  designated Python test area and keep the inventories and CI registration aligned.
- Separate unit, integration, regression, numerical, and platform-specific evidence.
  Report exactly what was run; do not infer a pass from an unrelated suite or an older CI
  run.

### Self-check regression to remember

A device-versus-host viscous face-flux self-check reported zero differing faces while the
flow field contained NaN. The check classified a face with
`relative = |a - b| / scale > tolerance`; every comparison with NaN is false, so
non-finite values took the "agrees" branch and the diagnostic silently certified the
broken arm. Non-finite values are now counted separately and always fail the check.

Two durable rules follow from this, and they apply to any comparison that gates a
numerical claim (device versus host, reference versus candidate, file versus file):

1. A comparison must classify non-finite inputs before doing arithmetic on them. A
   relative- or absolute-error test alone cannot detect NaN or Inf.
2. A diagnostic label must come from the predicate the solver itself uses. Marking every
   face below `nBFaces` as "wall" also labelled inlet, outlet and interface faces;
   wall means `bcType == SOLID_SURFACE`.

Guard: `CompareViscousFaceFlux` in `codes/uns/include/ViscousFluxSelfCheck.h` with
`tests/solver/viscous_flux_selfcheck_test.cpp`. Keep the comparison logic out of the
solver loop so the rules can be tested without a mesh, a solver, or a device.

## 7. Make each change a complete, reviewable slice

- Prefer a coherent delivery batch: include implementation, discriminating tests,
  directly related documentation, test inventory/CI registration, and evidence as
  applicable.
- Do not split work into arbitrary file-by-file or one-fix-per-commit submissions.
  Batch mutually independent, low-risk changes that are ready together into one commit
  when they do not require separate review, release, or rollback boundaries. This
  reduces redundant CI runs and queue time.
- Keep changes together when they form one behavior or architecture slice, even if they
  touch many files. Split commits only when the changes have a meaningful independent
  review/revert boundary, materially different risk, or dependency/order requirement.
  Do not combine changes whose interaction would make validation or rollback ambiguous.
- Prefer fewer, logically organized commits over many tiny commits; commit count is an
  engineering cost because each pushed commit may trigger another CI cycle.
- Preserve existing behavior unless an intentional change is documented and tested.
- Avoid hard-coded build or test file lists when the project intentionally uses a
  discovery or glob mechanism; follow the established convention for that subsystem.
- Keep source files within the repository's encoding/style constraints, including the
  C++ ASCII-source requirement.

## 8. Required pre-change and post-change review

Before editing:

1. Confirm the target branch and current HEAD; for ongoing development, use the latest
   `hexin` unless the user explicitly specifies otherwise.
2. Read this document, `AGENTS.md`, the current `docs/AI_CONTEXT.md` handoff, and the
   owning architecture/contract page relevant to the change.
3. Search for existing helpers and regression tests before adding new path, process,
   filesystem, UI, mesh, or workflow logic.
4. State the behavior contract and the evidence that will demonstrate it.

After editing:

1. Add a regression test for the root cause, not only the visible symptom.
2. Run the narrowest relevant tests first, then broader tests appropriate to the change.
3. Check that no generated artifacts or temporary files are written into the source tree.
4. Review displayed and serialized text for actual versus escaped newlines, indentation,
   section spacing, and format-appropriate rendering; test the consumer-visible value.
5. Update the owning principle/architecture/experience record when the change teaches a
   reusable lesson.
6. Report the exact commit, test commands and outcomes, CI status for that exact commit,
   and anything not verified. Never claim success without evidence.

## 9. When to record an engineering lesson

Add or update a durable lesson when any of these occurs:

- a previously fixed defect is reintroduced;
- a platform-specific behavior causes a cross-platform regression;
- two modules independently implement the same policy;
- a test passed while failing to check the intended contract;
- a source-tree, workspace, process-lifecycle, or cleanup boundary is violated;
- an example's name or documentation misrepresents what it actually tests;
- a recurring review comment reveals a missing repository-wide convention.

Use this compact format in the owning document:

| Field | What to record |
|---|---|
| Symptom | What failed or was misleading |
| Root cause | The underlying semantic or architectural mistake |
| Rule | The reusable rule that prevents recurrence |
| Guard | The test, static check, or review step that enforces it |
| Scope | The modules or workflows to which it applies |

Do not record every transient command failure. Record the generalizable lesson, link the
fixing commit or test where useful, and update the rule if later evidence changes it.

### Recorded lesson: bisect a device-path failure before accepting a plausible root cause

| Field | What to record |
|---|---|
| Symptom | On the multi-zone viscous flagship the residual froze at its step-2 value for 20 steps while the CPU arm converged normally (gate residual 2.0e-6 / aero 3.6e-2). The fastest explanation — the gradient was never downloaded to the host — fit the first timer (`gradient_download=0`). A one-line fix forced the download and added four passing unit tests, yet the next 20-step run was worse: residual 1.4e-4 and divergence starting at step 1. |
| Root cause | The first hypothesis was never discriminated against its alternative. A three-way bisection on the same grid showed: device flux alone passes (residual 3.4e-21, job `129083701`), full host passes (residual 0, job `129082789`), and device gradient on fails in both the original and "fixed" code. The defect is in the device gradient kernel on a multi-zone field, not in the host download; forcing the download only exposed the wrong gradient earlier. The tempting fix was reverted. |
| Rule | Treat a plausible root cause as a hypothesis until a discriminating experiment separates it from the next candidate. When changing a device/host hand-off, require the numeric result to improve before calling it fixed; a positive kernel timer and a green truth-table unit test prove the path was taken, not that the values are correct. Crossed configurations (viscous × multi-zone) need their own evidence. |
| Guard | Keep `parse-xb-device-path.py` as the authoritative path-shape report (`DEVICE_FLUX_ON`/`DEVICE_GRADIENT_ON`/`TIMING_USABLE`), but do not encode an unvalidated hand-off rule into it. Record bisection jobs with their residual verdicts in the handoff so the next reader sees which arm passed. |
| Scope | Any accelerator defect with more than one plausible cause; especially device gradient / interface paths where a timer can confirm execution without confirming correctness. |

### Recorded lesson: reject a failed measurement before interpreting it

| Field | What to record |
|---|---|
| Symptom | A 200-step flagship run was reported with an absolute path timer of 0 for every category and `HIPLOG_MISSING`; earlier attempts were interpreted as OOM, private-memory exhaustion and a compiler-flag problem before the real cause — a shell comment inside a backslash continuation that swallowed every `VAR=` — was found. |
| Root cause | Measurement drivers were trusted as evidence without first proving that the launched process received its configuration and produced output. The gate itself also called `sys.exit(1)` on a numeric mismatch before emitting the device-path report, so the most diagnostic artifact was missing exactly when it was needed. |
| Rule | A run with no output, a zeroed timer table, or a missing backend banner is not a failed performance run; it is a failed measurement. Diagnose the harness before the solver. A gate must always emit its configuration and path-shape report, even when the numeric comparison fails. |
| Guard | `ci/kunshan/f2-main-solver-cross-backend-residual.sh` now records `numeric_rc` and prints `DEVICE_PATH_REPORT` on both pass and fail; `parse-xb-device-path.py` exits 2 on missing logs or mixed device/host paths. |
| Scope | Cluster gate scripts, paired A/B drivers, and any workflow where a shell wrapper assembles the runtime environment. |

### Recorded lesson: a build without an optimization level is a failed measurement basis

| Field | What to record |
|---|---|
| Symptom | Every host stage of the production 3D solver ran about an order of magnitude slower than its historical CI numbers in both the CPU and the HIP arm (8-core CPU 2501 ms/step on the 8-zone flagship; a 37k-cell per-cell update loop costing 42 ms/step). For days the gap was attributed to a "CPU-side slow anomaly", blocked every end-to-end CPU/GPU ratio and was about to be bisected in the solver. |
| Root cause | The fixed-workspace configure (`scripts/build-accel.sh`) never set `CMAKE_BUILD_TYPE`, so CMake applied no `-O` to the host code (`CMAKE_CXX_FLAGS_RELEASE` empty, GCC default `-O0`) while the HIP flags carried an explicit `-O3` because `OneFLOWAccelSDK.cmake` only patched the device side. The CI scripts passed `-DCMAKE_BUILD_TYPE=Release`; the workspace flow had lost it. |
| Rule | Compiler flags are part of the measurement basis. Before quoting any stage or end-to-end time, read `CMAKE_BUILD_TYPE`, `CMAKE_CXX_FLAGS_RELEASE` and `CMAKE_HIP_FLAGS` from the build's `CMakeCache.txt` and keep that record with the numbers; an unoptimized host build is never a CPU baseline. Changing the build type needs the same numeric evidence as a code change (res.dat bit-identity in both arms plus the device selfchecks), because the device floating-point safety flags (`-ffp-contract=off`) must not depend on the build type. |
| Guard | `build-accel.sh --build-type` prints the chosen type and the probe scripts tee `build-flags.txt` next to the evidence; `OneFLOWAccelSDK.cmake` adds `-fno-fast-math -ffp-contract=off` regardless of build type and only delegates the optimization level to it. |
| Scope | Any performance claim from the Kunshan workspace build, CPU baselines, and the CPU/GPU ratios derived from them. |

### Recorded lesson: attribute a fixed stage cost to the library call before touching the algorithm

| Field | What to record |
|---|---|
| Symptom | The CPU arm of the 8-zone flagship paid a partition-independent ~1 s/step in one host stage (`boundary_calc_face_bc`), the same at -O0 and -O3. The merged max-over-ranks stage table showed it as one slow zone with seven ranks waiting in `interface_host_mpi`, and a zone-specific BC investigation (and a partition re-balance) were about to be planned on that reading. Every CPU/GPU ratio on the platform carried it: the 8-core CPU looked 2.1x slower than its balanced work. |
| Root cause | Four of the eight zones owned all 6,144 far-field faces (`BC_REGION_CENSUS`), and `NsBcSolver::FarFieldBc` calls `pow` on each. The argument is the free-stream density to the last bit, `pow(1 + 2^-52, 2.5 + 1 ulp)`, which glibc 2.17 (the Kunshan CentOS 7.6 userland) routes into its critical-region multi-precision path at ~153 us per call; `pow(1 + 1e-9, 2.5)` costs 63 ns in the same process, glibc >= 2.28 has no such slow path, and the host FP control state (MXCSR, FTZ/DAZ, `hipInit`) was excluded by switching it inside the running process. A library artifact of the platform, not an algorithm problem; the device boundary is unaffected. |
| Rule | A stage cost that does not move with the optimization level is not arithmetic: find the library call first. Split the timer by the dispatch identity (BC family), count the items behind it (faces per zone), then time the suspect library call inside the real process with an `LD_PRELOAD` tracer that prints its arguments in `%a` - and benchmark those exact arguments, because a plausible-looking argument (`1 + 1e-9`) missed the slow region by nine orders of magnitude. A CPU baseline measured on a platform with an old libm is a property of that platform: quote the glibc version with the number and state the artifact. Removing such an artifact changes the host oracle's floating-point path and needs the same explicit review as any numeric change. |
| Guard | `boundary_calc_face_bc` is split by BC family (`boundary_face_bc_*` stage rows) and `BC_REGION_CENSUS` prints faces per zone whenever the stage profiler is on; cluster scripts `of-bcprobe.sh` (family split, pow trace, micro-benchmark) and `of-fpenv.sh` (control-state phases, slow-call argument capture, no rebuild) reproduce the attribution. |
| Scope | Every CPU baseline, CPU/GPU ratio and "cores per card" statement derived from the Kunshan workspace build, and any future "fixed cost" seen in a host stage. |

### Recorded lesson: a strict comparison at the rounding-noise floor is a bitwise-reproducibility check, not an accuracy measure

| Field | What to record |
|---|---|
| Symptom | Replacing `pow(v, 2.5)` by `v*v*sqrt(v)` in the far-field BC (both forms within 1 ulp of the exact power; host and device changed together) left the flagship's residual and force histories bitwise identical over 200 steps and moved only 1.78% of the restart words by <= 4.4e-16, yet the CPU strict suite went 5/5 -> 4/5: `plateuns2dslau2_34950_35000` reported max_abs 1.437e-15 against an absolute 1e-15 tolerance, where it had been exactly 0.0. |
| Root cause | The case is a 50-step continuation of a 34,950-step run whose residuals are 1e-10 to 3e-8, the roundoff floor of the iteration. At that level a residual value is accumulated rounding noise: a 1-ulp change in one flux term shows up as a 1e-10 relative change on the very first continued step and jitters in the 1e-18 to 1e-15 band afterwards. The previous run reproduced the baseline bit for bit only because it used the same arithmetic on the same libm. |
| Rule | Read the magnitude of a failing strict residual before reading its tolerance. If the field is at 1e-10..1e-8, the comparison tests bitwise reproducibility of rounding noise, and any legitimate change of arithmetic form, compiler optimisation or libm fails it without any loss of accuracy. Say so explicitly; then either regenerate the baseline under review or keep the old form. Do not widen the tolerance, and do not describe the failure as a precision problem. Changes this small are proved by direct old-vs-new token and word comparison (residual/aerodynamic histories and restart arrays), never by the suite verdict alone. |
| Guard | The CPU strict suite catches it (its verdict is a decision point, not a bug report); `of-ffpow.sh` writes `oldnew-<stage>.tsv` with per-file differing-value counts and worst differences for both arms whenever an arithmetic form changes. A continuation case at the floor stays in the suite as a reproducibility sentinel. |
| Scope | Any change to a kernel's arithmetic form, to libm usage (`pow`/`exp`/`sqrt` rewrites), to the optimisation flags of the host build, or to the platform, judged against the strict residual baselines. |


## 10. Practical text-output review checklist

Use this checklist whenever a change builds, joins, serializes, exports, or renders
human-readable text. It applies to GUI details, run reports, diagnostics, generated
documentation, and command-line summaries.

- [ ] Identify the output contract first: plain text, rich text/Markdown, HTML, or
  serialized data. Do not mix the escaping rules of one format with another.
- [ ] Inspect the final value at the consumer boundary (for example,
  `QPlainTextEdit.toPlainText()`, the exported file contents, or captured terminal
  output), not only the source literal or intermediate data structure.
- [ ] Verify actual line breaks and section boundaries. For Python, `"\\n"` is a
  line-feed delimiter; `"\\\\n"` is the visible two-character escape spelling.
- [ ] Check blank lines between sections, indentation, heading underlines, list
  markers, and whether long lines remain readable.
- [ ] Check that no unintended escaped control sequences (such as visible
  `\\n`, `\\t`, or `\\r`) leak into human-readable output. Escaped spellings
  are valid only when the output format explicitly requires them.
- [ ] For JSON/YAML or other machine-readable output, parse the serialized result
  back and assert the semantic value; do not judge correctness from visual appearance
  alone.
- [ ] Add regression assertions for both the required representation and the
  forbidden representation. Prefer checking the public widget/export result over
  private formatting helpers.
- [ ] Review representative empty, single-section, and multi-section cases when
  those states are supported.

A review is not complete merely because the source compiles or the serializer emits
syntactically valid data. The rendered or round-tripped consumer value must satisfy
the declared output contract.
