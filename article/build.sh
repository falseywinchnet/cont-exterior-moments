#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3 -B figures.py
tectonic cont.tex
