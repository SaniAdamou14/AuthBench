#!/usr/bin/env bash
# The authors' Euler code (iHeartGraph/Euler at b6ab8fd; no licence, so run here, never
# redistributed) on this machine's LANL files, editing only the paths its README asks for.
#
#   bash scripts/euler_original.sh <out_dir> <learning_rate> <patience> [repetitions]
#
# Same environment as the October 2026 run: Python 3.10, torch 1.13.1+cpu, PyG 2.2.0.
# `run.py -w 4 -d 0.5 -e GCN -i PRED`, the GCN + GRU predictor of the paper's table VI.

set -euo pipefail

OUT="$(realpath -m "$1")"
LR="$2"
PATIENCE="$3"
TESTS="${4:-5}"
ROOT="${EULER_ROOT:-${HOME}/euler_original}"
DATA="${EULER_DATA:-${HOME}/euler_original_data}"
COMMIT=b6ab8fdf0adbc7fb1ad1e8968b2dff3ce7245b02
AUTHBENCH="$(pwd)"
mkdir -p "${OUT}" "${DATA}"

if [[ ! -d "${ROOT}/.git" ]]; then
    git clone https://github.com/iHeartGraph/Euler "${ROOT}"
fi
git -C "${ROOT}" checkout -q "${COMMIT}"
git -C "${ROOT}" checkout -q -- .
cd "${ROOT}/lanl_experiments"
sed -i "s|^LANL_FOLDER = .*|LANL_FOLDER = \"${DATA}/split/\"|" loaders/load_lanl.py
sed -i "s|^RED = .*|RED = \"${DATA}/redteam.txt\"|; s|^SRC = .*|SRC = \"${DATA}/auth.fifo\"|; s|^DST = .*|DST = \"${DATA}/split/\"|" loaders/split.py
sed -i "s|^OUTPATH = .*|OUTPATH = \"${OUT}/\"|" run.py
git -C "${ROOT}" diff > "${OUT}/paths.diff"
echo "commit: $(git -C "${ROOT}" rev-parse HEAD)" > "${OUT}/commit.txt"

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
    uv venv --python 3.10 "${ROOT}/.venv"
    uv pip install --python "${ROOT}/.venv/bin/python" torch==1.13.1 --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python "${ROOT}/.venv/bin/python" torch-scatter==2.1.0 torch-sparse==0.6.16 torch-cluster==1.6.0 --find-links https://data.pyg.org/whl/torch-1.13.0+cpu.html --no-build-isolation
    uv pip install --python "${ROOT}/.venv/bin/python" torch-geometric==2.2.0 numpy==1.23.5 pandas==1.4.3 scikit-learn==1.1.1 scipy==1.9.3 joblib==1.1.0 tqdm==4.64.1 psutil==5.9.0
fi
"${ROOT}/.venv/bin/python" -m pip freeze > "${OUT}/pip_freeze.txt" 2>/dev/null \
    || uv pip freeze --python "${ROOT}/.venv/bin/python" > "${OUT}/pip_freeze.txt"

# Their loader reads the uncompressed files once, into per-day files under split/.
if [[ ! -f "${DATA}/split/.done" ]]; then
    mkdir -p "${DATA}/split"
    zcat "${AUTHBENCH}/data/raw/redteam.txt.gz" > "${DATA}/redteam.txt"
    rm -f "${DATA}/auth.fifo"
    mkfifo "${DATA}/auth.fifo"
    zcat "${AUTHBENCH}/data/raw/auth.txt.gz" > "${DATA}/auth.fifo" &
    feeder=$!
    ../.venv/bin/python loaders/split.py
    wait "${feeder}"
    touch "${DATA}/split/.done"
fi

# Killed first if memory runs out: the AuthBench evaluations must survive it.
echo 1000 > /proc/self/oom_score_adj || true
../.venv/bin/python -u run.py -w 4 -t "${TESTS}" -d 0.5 -e GCN -i PRED \
    --lr "${LR}" --patience "${PATIENCE}"
