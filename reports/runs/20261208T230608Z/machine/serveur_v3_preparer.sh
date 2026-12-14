#!/usr/bin/env bash
# Server preparation for the AuthBench v3 run (run once, as root, on the new server).
#
#   bash serveur_v3_preparer.sh   (file name kept from the run)
#
# Installs the tools, clones AuthBench at the tag v3.0.1-freeze and checks the commit, downloads the
# LANL data from the Imperial College mirror (resumable) and compares their SHA-256 with those of
# the October run. Starts no computation: the rehearsal and the run are started by hand.

set -euo pipefail

TAG=v3.0.1-freeze
COMMIT=5b92be25476a702435efab24711f219b5f188372
MIRROR=https://lanl.ma.ic.ac.uk/data/cyber1
AUTH_SHA_OCT=eee54f2ee202756f25e403b7b896ec1d4c6152f1ab65fc1b5beb3a3187faf53d
RED_SHA_OCT=e8ffba5383035389b0de67ccbe8ec61ba10d3cb4467e754cb9f5188b3d7a4aff

echo "== 1. Tools"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q git curl tmux ca-certificates
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"
uv --version

echo "== 2. Code at the tag ${TAG}"
cd "${HOME}"
if [[ ! -d AuthBench/.git ]]; then
    git clone https://github.com/SaniAdamou14/AuthBench.git
fi
cd AuthBench
git fetch -q --tags origin
git checkout -q "${TAG}"
HEAD_NOW="$(git rev-parse HEAD)"
if [[ "${HEAD_NOW}" != "${COMMIT}" ]]; then
    echo "ERROR: HEAD = ${HEAD_NOW}, expected ${COMMIT}. Do not start the run." >&2
    exit 1
fi
echo "OK: ${TAG} = ${HEAD_NOW}"
git status --short | head

echo "== 3. LANL data (Imperial College mirror)"
mkdir -p data/raw
# Sizes listed by the mirror on 5 December 2026; a complete file is not downloaded again,
# a partial one resumes where it stopped.
fetch() {
    local name="$1" size="$2"
    if [[ -f "data/raw/${name}" && "$(stat -c %s "data/raw/${name}")" == "${size}" ]]; then
        echo "${name} already complete"
    else
        curl -fL --retry 5 -C - -o "data/raw/${name}" "${MIRROR}/${name}"
    fi
    if [[ "$(stat -c %s "data/raw/${name}")" != "${size}" ]]; then
        echo "ERROR: ${name} does not have the expected size (${size} bytes). Run the script again." >&2
        exit 1
    fi
}
fetch redteam.txt.gz 4858
fetch auth.txt.gz 7626505167
ls -l data/raw
sha256sum data/raw/auth.txt.gz data/raw/redteam.txt.gz | tee "${HOME}/raw_sha256_v3.txt"
AUTH_SHA="$(sha256sum data/raw/auth.txt.gz | cut -d' ' -f1)"
RED_SHA="$(sha256sum data/raw/redteam.txt.gz | cut -d' ' -f1)"
if [[ "${AUTH_SHA}" == "${AUTH_SHA_OCT}" && "${RED_SHA}" == "${RED_SHA_OCT}" ]]; then
    echo "OK: files byte-identical to those of the run of 22 October 2026"
else
    echo "WARNING: SHA-256 differs from October's. Do not start the run: send this output to Claude." >&2
fi

echo "== 4. Machine"
nproc
free -g
df -h .
echo "Preparation finished. Next step: the rehearsal, in tmux (see the guide)."
