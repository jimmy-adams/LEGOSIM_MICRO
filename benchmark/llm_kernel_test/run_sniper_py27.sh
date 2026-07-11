#!/usr/bin/env bash
set -e

ROOT="${SIMULATOR_ROOT:-/proj/xcohdstaff5/huji/LEGOSIM_MICRO}"
LEGOSIM_CONDA_ROOT="${CONDA_PREFIX:-/proj/xcohdstaff5/huji/conda_envs/legosim}"
PY27_ROOT="${SNIPER_PY27_ROOT:-/proj/xcohdstaff5/huji/conda_envs/gem5_chips_py27}"

if [ ! -x "$PY27_ROOT/bin/python" ]; then
    echo "Missing Python2 runtime for Sniper: $PY27_ROOT/bin/python" >&2
    echo "Set SNIPER_PY27_ROOT to a conda environment with Python 2.7." >&2
    exit 127
fi

export PATH="$LEGOSIM_CONDA_ROOT/bin:$PY27_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$LEGOSIM_CONDA_ROOT/lib:$PY27_ROOT/lib:${LD_LIBRARY_PATH:-}"

exec "$PY27_ROOT/bin/python" "$ROOT/snipersim/run-sniper" "$@"
