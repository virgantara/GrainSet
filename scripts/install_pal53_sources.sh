#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external
clone() {
    local url="$1" dest="$2"
    if [ ! -e "$dest" ]; then git clone "$url" "$dest"; fi
    git -C "$dest" rev-parse --verify HEAD
}
clone https://github.com/JordanAsh/badge.git external/badge
clone https://github.com/ozansener/active_learning_coreset.git external/coreset
clone https://github.com/google/active-learning.git external/google-active-learning
python scripts/pal53_upstream.py --pin
