#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
test -f build/libthin.so || sh build.sh
python3 -B checks/corpus.py
cxx=${CXX:-c++}
set -- -std=c++20 -ffp-contract=off -Wall -Wextra -Wconversion -Werror -pedantic -Inative -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
export UBSAN_OPTIONS=halt_on_error=1
export ASAN_OPTIONS=${ASAN_OPTIONS:-halt_on_error=1}
"$cxx" "$@" native/*.cpp checks/native.cpp -o build/check-sanitized
build/check-sanitized build/cases.bin
"$cxx" "$@" -DCONT_MODE=0 native/space.cpp native/chart.cpp checks/stencils.cpp -o build/sat-sanitized
build/sat-sanitized
"$cxx" "$@" native/*.cpp checks/work.cpp -o build/work-sanitized
build/work-sanitized
