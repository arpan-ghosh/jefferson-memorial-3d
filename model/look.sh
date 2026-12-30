#!/bin/bash
# build, render the given views on the PC, tile them:  look.sh out.jpg [check] view view ...
cd "$(dirname "$0")"; PY=${PY:-python3}; o=$1; shift; $PY build.py > out/build.log || { tail -5 out/build.log; exit 1; }; rm -f out/preview/*.jpg
./pc.sh preview "$@" >/dev/null || exit 1; l=(); for v in "$@"; do [ "$v" = check ] || l+=("out/preview/$v.jpg"); done; $PY sheet.py out/$o "${l[@]}"
