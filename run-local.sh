#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/app:$PWD/src"
export PYTHONDONTWRITEBYTECODE=1
interpreter="${GOLBASI_PYTHON:-python3}"
if [ "$(uname -s)" = Darwin ]; then
  bundled_omp="$("$interpreter" -c 'import importlib.util,pathlib; s=importlib.util.find_spec("sklearn"); print(pathlib.Path(s.origin).parent/".dylibs")')"
  omp="${GOLBASI_OMP_DIR:-$bundled_omp}"
  if [ -f "$omp/libomp.dylib" ]; then
    export DYLD_LIBRARY_PATH="$omp${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
  fi
fi
exec "$interpreter" "$@"
