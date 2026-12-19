#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p build
cxx=${CXX:-c++}
set -- -std=c++20 -ffp-contract=off -Wall -Wextra -Wconversion -Werror -pedantic -Inative
src="native/space.cpp native/chart.cpp native/pressure.cpp native/return.cpp native/elastic.cpp native/thin.cpp"
"$cxx" "$@" -O3 -fPIC -shared $src -o build/libthin.so
"$cxx" "$@" -O3 -fPIC -shared checks/count.cpp -o build/libcount.so
if [ "${CONTROLS:-0}" = 1 ]; then
    for i in 0 1 2 3 4 5; do
        "$cxx" "$@" -O3 -fPIC -shared -DCONT_MODE="$i" $src -o "build/libstage$i.so"
    done
fi
"$cxx" "$@" -DCONT_MODE=0 -O2 native/space.cpp native/chart.cpp checks/stencils.cpp -o build/stencils
build/stencils
"$cxx" "$@" -O2 checks/work.cpp build/libthin.so -o build/check-work
build/check-work
