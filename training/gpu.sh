#!/usr/bin/env bash
# Run from WSL2 or via wsl.exe -d Ubuntu --exec bash training/gpu.sh ...
set -euo pipefail
cd "$(dirname "$0")/.."
envdir="${NEUROLENS_ENV:-$HOME/.venvs/neurolens-gpu}"
if [[ "${1:-}" == setup ]]; then
    if [[ ! -x "$envdir/bin/python" ]]; then
        python3 -m venv "$envdir"
    fi
    "$envdir/bin/python" -m pip install --only-binary=:all: -r training/requirements-gpu.txt -c training/gpu-lock.txt
    "$envdir/bin/python" -m pip check
    exit
fi
if [[ ! -x "$envdir/bin/python" ]]; then
    echo "Run bash training/gpu.sh setup first" >&2
    exit 1
fi
export VIRTUAL_ENV="$envdir"
export PATH="$envdir/bin:$PATH"
for lib in "$envdir"/lib/python*/site-packages/nvidia/*/lib; do
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
for cuda in "$envdir"/lib/python*/site-packages/nvidia/cuda_nvcc; do
    export PATH="$cuda/bin:$PATH"
    export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_cuda_data_dir=$cuda"
done
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec "$envdir/bin/python" -m "$@"
