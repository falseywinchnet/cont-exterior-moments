#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
CONTROLS=1 sh build.sh
python3 -B demo.py --check
python3 -B checks/laws.py
python3 -B checks/frozen.py
python3 -B checks/replication.py
python3 -B checks/stronger.py
python3 -B checks/refine.py
python3 -B -m checks.rough
python3 -B show/capture.py
python3 -B checks/benchmark.py
python3 -B verify.py
