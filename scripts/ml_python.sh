#!/bin/sh
# Run the approved project ML environment; optional local links expose host CUDA.
set -eu
agentix_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
agentix_driver_dir="$agentix_root/.venv-ml/lib/nvidia-driver"
if [ -d "$agentix_driver_dir" ]; then
    LD_LIBRARY_PATH="$agentix_driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
fi
OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS
exec "$agentix_root/.venv-ml/bin/python" "$@"
