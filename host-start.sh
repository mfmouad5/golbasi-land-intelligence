#!/bin/sh
set -eu
python -m webgis.bootstrap
exec python -m webgis.gateway --bind 0.0.0.0 --port "${PORT:-10000}" \
    --browser-origin "$GOLBASI_BROWSER_ORIGIN" --assets "$GOLBASI_ASSETS" \
    --runtime /tmp/golbasi-runtime/app-state
