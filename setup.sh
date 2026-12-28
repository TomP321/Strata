#!/bin/sh
# Strata for Linux. The Terminal's sources and everything setup writes for it live in terminal/.
# Model files are a separate download. An existing model directory can stay where it is.
set -eu
cd "$(dirname "$0")" || exit 1
[ -x terminal/.venv/bin/python ] || python3 -m venv terminal/.venv
py=terminal/.venv/bin/python
"$py" -m pip install -r terminal/requirements.txt
"$py" -B terminal/tools/strata_runtime.py "$@"
if [ -z "${CUDACXX:-}" ] && ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  CUDACXX=/usr/local/cuda/bin/nvcc
  export CUDACXX
fi
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-3}"
echo "Strata is ready. Set STRATA_MODEL_DIR to the folder holding Mix-128G, its BF16 projector and dspark/ and run terminal/strata check."
