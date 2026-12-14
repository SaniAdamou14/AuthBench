#!/usr/bin/env bash
# Autopilot: waits for the rehearsal to end, checks it, then starts the full run.
set -u
export PATH="$HOME/.local/bin:$PATH"
cd ~/AuthBench
LOG=~/autopilot.log
say() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$LOG"; }
say "autopilot started; waiting for the rehearsal to end (tmux run)"
while tmux has-session -t run 2>/dev/null; do sleep 30; done
REH=reports/runs/20261208T170201Z
say "rehearsal finished: $REH"
git rev-parse HEAD | tee -a "$LOG"
ok=1
[[ -f "$REH/run.json" ]] || { say "FAILURE: no run.json"; ok=0; }
grep -q "a protocol or the fidelity check failed" "$REH/run.log" && { say "FAILURE: a protocol failed"; ok=0; }
[[ "$(git rev-parse HEAD)" == 5b92be25476a702435efab24711f219b5f188372 ]] || { say "FAILURE: commit changed"; ok=0; }
[[ -z "$(git status --porcelain | grep -v 'reports/runs/\|data/')" ]] || { say "WARNING: files modified in the repository"; }
if ((ok == 0)); then say "the full run is NOT started"; exit 1; fi
say "rehearsal valid; memory peak: $(sort -k2 -n $REH/memory.log | tail -1)"
say "starting the full run (SCORING_JOBS=4, REUSE_INTERIM=1)"
tmux new -d -s full "cd ~/AuthBench && export PATH=\$HOME/.local/bin:\$PATH && REUSE_INTERIM=1 SCORING_JOBS=4 HOURLY_EUR=0.857 RAW_SOURCE='Imperial College mirror lanl.ma.ic.ac.uk/data/cyber1, downloaded 2026-12-08; SHA-256 identical to the 2026-10-22 run' bash scripts/run_lanl.sh 2>&1 | tee ~/full.log"
sleep 20
say "full run started"
while tmux has-session -t full 2>/dev/null; do sleep 60; done
say "full run finished"
ls -l reports/runs/*.tar.gz | tee -a "$LOG"
sha256sum reports/runs/*.tar.gz | tee -a "$LOG"
