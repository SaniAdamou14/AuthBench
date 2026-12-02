#!/usr/bin/env bash
# One reproducible LANL run on a rented machine, from a clean checkout to an archive.
#
# Prerequisites on the machine: git, curl, and uv (https://docs.astral.sh/uv/). The download
# happens on the machine itself. Required unless data/raw already holds both files:
# AUTHBENCH_LANL_EMAIL, the address LANL's data-use form asks for. RAW_SOURCE describes where
# pre-placed raw files came from, for the log. Optional: HOURLY_EUR, the machine's price per
# hour, for the cost line (default 0.4431, the Hetzner CCX43 price quoted when the run was
# planned); SCORING_JOBS, processes scoring each protocol (default 4); REHEARSAL=1, a short run
# on two test days with few resamples, no fidelity check and no authors' code, to measure time
# and memory before the full run; REUSE_INTERIM=1, keep the conversion a previous run on this
# machine made and logged, instead of converting the 58 days again.
#
#   AUTHBENCH_LANL_EMAIL=you@example.org bash scripts/run_lanl.sh
#
# Steps: locked install, preflight, download, conversion of all 58 days, then for each protocol
# (`temporal`, the published one, and `harmonised`, Larroche's) the feature store and the
# evaluation with the autoencoders and Euler, Euler's fidelity check beside them, then the
# authors' Euler code alone (scripts/euler_original.sh). Every step's output,
# the machine, the commit, the durations and the cost go under reports/runs/<run id>/, which is
# archived at the end.

set -euo pipefail

HOURLY_EUR="${HOURLY_EUR:-0.4431}"
SCORING_JOBS="${SCORING_JOBS:-4}"
REHEARSAL="${REHEARSAL:-0}"
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="reports/runs/${RUN_ID}"
mkdir -p "${RUN_DIR}"
START="$(date +%s)"

# Used memory every 30 s, to size SCORING_JOBS from the rehearsal.
(while sleep 30; do echo "$(date -u +%T) $(free -m | awk '/^Mem:/ { print $3 }') MiB"; done) \
    > "${RUN_DIR}/memory.log" &
SAMPLER=$!
trap 'kill "${SAMPLER}" 2> /dev/null || true' EXIT

log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "${RUN_DIR}/run.log"; }

step() {
    local name="$1"
    shift
    local began
    began="$(date +%s)"
    log "start ${name}: $*"
    "$@" 2>&1 | tee "${RUN_DIR}/${name}.log"
    log "done ${name} in $(($(date +%s) - began)) s"
}

{
    echo "run_id: ${RUN_ID}"
    echo "commit: $(git rev-parse HEAD)"
    echo "dirty: $(git status --porcelain | wc -l) changed paths"
    uname -a
    echo "cpus: $(nproc)"
    free -g
    df -h .
} > "${RUN_DIR}/machine.txt"

step install uv sync --extra classical --extra deep --extra tracking --extra dev --locked --python 3.11
step preflight uv run authbench preflight
# Raw files already on disk (e.g. from a mirror when csr.lanl.gov is unreachable) are kept, and
# their provenance is logged; the conversion still checks the published row count.
if [[ -f data/raw/auth.txt.gz && -f data/raw/redteam.txt.gz ]]; then
    log "raw files present, download skipped; source: ${RAW_SOURCE:-unrecorded}"
    sha256sum data/raw/auth.txt.gz data/raw/redteam.txt.gz | tee -a "${RUN_DIR}/raw_sha256.txt"
else
    : "${AUTHBENCH_LANL_EMAIL:?set AUTHBENCH_LANL_EMAIL to the address the LANL data-use form requires}"
    step download uv run authbench data download --dataset lanl
fi
if [[ "${REUSE_INTERIM:-0}" == 1 && -d data/interim/auth ]]; then
    log "conversion reused: data/interim/auth from an earlier run on this machine (see its convert.log)"
else
    step convert uv run authbench data to-parquet data/raw/auth.txt.gz --out-dir data/interim/auth --dataset lanl --overwrite
fi

protocol() {
    local split="$1"
    local short=()
    if ((REHEARSAL)); then
        short=("eval.bootstrap.n_resamples=200")
        if [[ "${split}" == harmonised ]]; then short+=("split.test_hours=[41,89]"); fi
        if [[ "${split}" == temporal ]]; then short+=("split.test_days=[11,12]"); fi
    fi
    step "features_${split}" uv run python -m authbench.pipeline.build_features "split=${split}" \
        "${short[@]}"
    step "evaluate_${split}" uv run python -m authbench.pipeline.train_eval "split=${split}" \
        runtime.deep_models=true runtime.euler=true "runtime.scoring_jobs=${SCORING_JOBS}" \
        "${short[@]}" \
        "paths.reports_dir=${RUN_DIR}/${split}" \
        "paths.tables_dir=${RUN_DIR}/${split}/tables" \
        "paths.figures_dir=${RUN_DIR}/${split}/figures" \
        "mlflow.tracking_uri=sqlite:///${RUN_DIR}/${split}/mlruns.db"
}

# The protocols and the fidelity check are independent and mostly single-threaded, so they run
# side by side (about 40 GB of RAM together, from the measured budgets in docs/scaling.md).
pids=()
for split in temporal harmonised; do
    mkdir -p "${RUN_DIR}/${split}"
    protocol "${split}" &
    pids+=("$!")
done
if ! ((REHEARSAL)); then
    step euler_fidelity uv run python scripts/euler_fidelity.py data/interim/auth data/raw/redteam.txt.gz "${RUN_DIR}" &
    pids+=("$!")
fi
failed=0
for pid in "${pids[@]}"; do
    wait "${pid}" || failed=1
done
if ((failed)); then
    log "a protocol or the fidelity check failed; see the step logs in ${RUN_DIR}"
    exit 1
fi

# The authors' code alone, after the evaluations: beside them it was killed for memory in October.
# Their code's default learning rate (0.005) and M5c's (0.01, from the paper's grid), both with
# the paper's patience of 10 (their code's default is 5, which the October run kept).
if ! ((REHEARSAL)); then
    for lr in 0.005 0.01; do
        step "euler_original_lr${lr}" bash scripts/euler_original.sh \
            "${RUN_DIR}/euler_original/lr${lr}" "${lr}" 10 5 \
            || log "the authors' code failed at lr ${lr}; the evaluations above stand"
    done
fi

SECONDS_TOTAL="$(($(date +%s) - START))"
HOURS="$(awk "BEGIN { printf \"%.2f\", ${SECONDS_TOTAL} / 3600 }")"
COST="$(awk "BEGIN { printf \"%.2f\", ${SECONDS_TOTAL} / 3600 * ${HOURLY_EUR} }")"
cat > "${RUN_DIR}/run.json" <<EOF
{
  "run_id": "${RUN_ID}",
  "commit": "$(git rev-parse HEAD)",
  "seconds": ${SECONDS_TOTAL},
  "hours": ${HOURS},
  "hourly_eur": ${HOURLY_EUR},
  "cost_eur": ${COST}
}
EOF
log "run finished in ${HOURS} h, about ${COST} EUR at ${HOURLY_EUR} EUR/h"
tar -czf "reports/runs/${RUN_ID}.tar.gz" -C reports/runs "${RUN_ID}"
log "archived to reports/runs/${RUN_ID}.tar.gz"
