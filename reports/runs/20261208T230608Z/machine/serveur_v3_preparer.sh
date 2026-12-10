#!/usr/bin/env bash
# Préparation du serveur pour le run AuthBench v3 (à lancer une fois, en root, sur le serveur neuf).
#
#   bash serveur_v3_preparer.sh
#
# Installe les outils, clone AuthBench au tag v3.0.1-freeze et vérifie le commit, télécharge les
# données LANL depuis le miroir d'Imperial College (reprise possible) et compare leurs SHA-256 à
# ceux du run d'octobre. Ne lance aucun calcul : la répétition et le run se lancent à la main.

set -euo pipefail

TAG=v3.0.1-freeze
COMMIT=5b92be25476a702435efab24711f219b5f188372
MIRROR=https://lanl.ma.ic.ac.uk/data/cyber1
AUTH_SHA_OCT=eee54f2ee202756f25e403b7b896ec1d4c6152f1ab65fc1b5beb3a3187faf53d
RED_SHA_OCT=e8ffba5383035389b0de67ccbe8ec61ba10d3cb4467e754cb9f5188b3d7a4aff

echo "== 1. Outils"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q git curl tmux ca-certificates
if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="${HOME}/.local/bin:${PATH}"
uv --version

echo "== 2. Code au tag ${TAG}"
cd "${HOME}"
if [[ ! -d AuthBench/.git ]]; then
    git clone https://github.com/SaniAdamou14/AuthBench.git
fi
cd AuthBench
git fetch -q --tags origin
git checkout -q "${TAG}"
HEAD_NOW="$(git rev-parse HEAD)"
if [[ "${HEAD_NOW}" != "${COMMIT}" ]]; then
    echo "ERREUR : HEAD = ${HEAD_NOW}, attendu ${COMMIT}. Ne pas lancer le run." >&2
    exit 1
fi
echo "OK : ${TAG} = ${HEAD_NOW}"
git status --short | head

echo "== 3. Données LANL (miroir Imperial College)"
mkdir -p data/raw
# Tailles annoncées par le miroir le 5 déc. 2026 ; un fichier déjà complet n'est pas retéléchargé,
# un fichier partiel reprend où il s'est arrêté.
fetch() {
    local name="$1" size="$2"
    if [[ -f "data/raw/${name}" && "$(stat -c %s "data/raw/${name}")" == "${size}" ]]; then
        echo "${name} déjà complet"
    else
        curl -fL --retry 5 -C - -o "data/raw/${name}" "${MIRROR}/${name}"
    fi
    if [[ "$(stat -c %s "data/raw/${name}")" != "${size}" ]]; then
        echo "ERREUR : ${name} n'a pas la taille attendue (${size} octets). Relancer le script." >&2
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
    echo "OK : fichiers identiques octet par octet à ceux du run du 22 oct. 2026"
else
    echo "ATTENTION : SHA-256 différent de celui d'octobre. Ne pas lancer : envoyer cette sortie à Claude." >&2
fi

echo "== 4. Machine"
nproc
free -g
df -h .
echo "Préparation terminée. Étape suivante : la répétition, dans tmux (voir le guide)."
