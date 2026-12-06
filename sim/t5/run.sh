#!/bin/bash
# One BLAS thread per worker process: the scripts parallelize with multiprocessing.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python "$@"
