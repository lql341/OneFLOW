#!/bin/bash
# 8-zone viscous flagship cross-backend gate for the host-gradient download rule.
#
# Why this exists
#   UNsVisFlux binds its face view to unsf.dqdx, i.e. the whole host cell
#   gradient field, and its loop touches both endpoints of every face.  The
#   device-packed interface exchange owns only the ghost slice and deliberately
#   leaves the host owned cells stale, so a viscous case must download the
#   resident gradient even when the packed exchange runs.
#
#   On one zone packedExchange is false and the download already happened
#   (commit 7d2637f61).  On a partitioned grid packedExchange turns on and the
#   old `downloadGradient && ! packedExchange` argument suppressed the download
#   again.  The 8-zone flagship gate then failed at residual 2.0e-6 while
#   1 zone, full host, and device-flux-only all passed.  Hypothesis (b) of
#   DEVELOPMENT_PRINCIPLES.md "bisect a device-path failure": the defect is in
#   which host gradient the viscous reader sees, not in the gradient kernel.
#
# What it measures
#   Runs the same 8-zone case twice on the same node in one job -- CPU oracle
#   and HIP -- and compares residual history, final aero row, and the final
#   flow file.  Both arms use the flagship profile (Roe / vismodel=3 / SA /
#   LU-SGS), so the viscous reader is active on both.
#
# Environment (all optional, sensible defaults):
#   OF_GATE_WS       workspace root           (default $HOME/oneflow)
#   OF_GATE_REPO     unpacked source tree     (default <ws>/src/OneFLOW)
#   OF_GATE_BIN      binary with both backends(default <ws>/build/app/bin/OneFLOW)
#   OF_GATE_STEPS    step count               (default 20)
#   OF_GATE_TAG      evidence subdirectory     (default gradient-visc-mz)
#   OF_GATE_GRID     grid file inside the case (default grid/m6wing-8.ofl)
#   OF_GATE_RANKS    ranks per arm             (default 8)
#
# Evidence goes to <ws>/evidence/gate/<jobid>/, with the gate's own
# cross-backend.tsv, device-path.txt, per-arm logs and stage tables.
set -euo pipefail

WS="${OF_GATE_WS:-$HOME/oneflow}"
REPO="${OF_GATE_REPO:-$WS/src/OneFLOW}"
BIN="${OF_GATE_BIN:-$WS/build/app/bin/OneFLOW}"
STEPS="${OF_GATE_STEPS:-20}"
TAG="${OF_GATE_TAG:-gradient-visc-mz}"
GRID="${OF_GATE_GRID:-grid/m6wing-8.ofl}"
RANKS="${OF_GATE_RANKS:-8}"

JOBID="${SLURM_JOB_ID:-manual}"
EVIDENCE="$WS/evidence/gate/$JOBID"
CASE_SRC="$REPO/test/cfd/m6wingroe_sa"

log() { printf '[of-gate] %s\n' "$*"; }
die() { printf '[of-gate] ERROR: %s\n' "$*" >&2; exit 1; }

log "job=$JOBID workspace=$WS"
log "repo=$REPO"
log "binary=$BIN"
log "steps=$STEPS ranks=$RANKS grid=$GRID"

# Every input must exist before the two runs start; a failed measurement is
# cheaper to diagnose than a failed comparison.
[ -d "$WS" ]      || die "workspace not found: $WS"
[ -d "$REPO" ]    || die "source tree not found: $REPO"
[ -x "$BIN" ]     || die "binary not executable: $BIN"
[ -d "$CASE_SRC" ]|| die "flagship case not found: $CASE_SRC"
[ -f "$REPO/ci/kunshan/f2-main-solver-cross-backend-residual.sh" ] \
    || die "gate script missing under $REPO"

# Confirm the binary really contains the rule under test.  A stale build is the
# single most common way to "prove" a fix that was never compiled in.
if command -v strings >/dev/null 2>&1; then
    if ! strings "$BIN" | grep -q 'ONEFLOW_ALLOW_VISCOUS_HIP_GRADIENT'; then
        die "binary does not contain the viscous-gradient switch; rebuild first"
    fi
fi
REVISION="unknown"
[ -f "$WS/src/REVISION" ] && REVISION="$(cat "$WS/src/REVISION")"
log "src/REVISION=$REVISION"

# The 8-zone grid is a fixture, not something this job should partition.  Fail
# early with the recipe instead of silently solving a different mesh.
[ -f "$CASE_SRC/$GRID" ] || die "grid '$GRID' missing; build the fixture first (runbook 1b)"

mkdir -p "$EVIDENCE"
{
    echo "job_id=$JOBID"
    echo "revision=$REVISION"
    echo "steps=$STEPS"
    echo "grid=$GRID"
    echo "ranks=$RANKS"
    echo "binary=$BIN"
    echo "binary_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
    echo "hostlist=${SLURM_JOB_NODELIST:-unknown}"
} > "$EVIDENCE/context.txt"

# Source the cluster environment when it is present; the gate needs MPI on PATH.
if [ -f "$WS/scripts/env.sh" ]; then
    # shellcheck disable=SC1091
    source "$WS/scripts/env.sh"
    log "sourced $WS/scripts/env.sh"
fi

export ONEFLOW_XB_SOURCE_CASE="$CASE_SRC"
export ONEFLOW_XB_BINARY="$BIN"
export ONEFLOW_XB_RUN_ROOT="$EVIDENCE/$TAG"
export ONEFLOW_XB_PROFILE=flagship
export ONEFLOW_XB_STEPS="$STEPS"
export ONEFLOW_XB_GRID_FILE="$GRID"
export ONEFLOW_XB_CPU_RANKS="$RANKS"
export ONEFLOW_XB_HIP_RANKS="$RANKS"
export ONEFLOW_XB_RES_REL_TOL="${ONEFLOW_XB_RES_REL_TOL:-1e-12}"
export ONEFLOW_XB_AERO_REL_TOL="${ONEFLOW_XB_AERO_REL_TOL:-1e-10}"

log "running cross-backend gate (flagship, $RANKS ranks)"
set +e
bash "$REPO/ci/kunshan/f2-main-solver-cross-backend-residual.sh" \
    2>&1 | tee "$EVIDENCE/gate.log"
GATE_RC=${PIPESTATUS[0]}
set -e

log "gate exit code: $GATE_RC"

# Report the comparison honestly, separating "the run failed" from "the numbers
# differ" -- the gate writes both even when the numeric check fails.
SUMMARY="$EVIDENCE/$TAG/cross-backend.tsv"
if [ -f "$SUMMARY" ]; then
    log "cross-backend summary:"
    sed 's/^/    /' "$SUMMARY"
else
    log "WARNING: no cross-backend.tsv; the gate did not reach the comparison"
fi

# The verdict is the residual row of the summary table, not the process exit
# code: the gate returns 1 on a numeric mismatch, which is the result we want
# to read rather than merely propagate.
VERDICT="unknown"
if [ -f "$SUMMARY" ]; then
    if grep -qE '^residual[[:space:]].*[[:space:]]pass$' "$SUMMARY"; then
        VERDICT="residual_pass"
    elif grep -qE '^residual[[:space:]]' "$SUMMARY"; then
        VERDICT="residual_fail"
    fi
fi
log "VERDICT=$VERDICT gate_rc=$GATE_RC"

# A residual pass with a non-zero exit code still means "check the log"; record
# both so a later reader does not have to guess which one to trust.
{
    echo "verdict=$VERDICT"
    echo "gate_exit_code=$GATE_RC"
    echo "steps=$STEPS"
    echo "ranks=$RANKS"
    echo "revision=$REVISION"
} > "$EVIDENCE/verdict.txt"

if [ "$VERDICT" = "residual_pass" ]; then
    log "RESULT: multi-zone viscous host-gradient rule validated"
    exit 0
fi

log "RESULT: gate did not pass; inspect $EVIDENCE"
exit 1
