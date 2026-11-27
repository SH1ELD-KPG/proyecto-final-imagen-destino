#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
python proyecto_final.py --csv data/ --texto texto --fuente fuente --salida salidas_ejemplo --contaminacion 0.05 --z-score 2.0 --umbral-precio 0.35
