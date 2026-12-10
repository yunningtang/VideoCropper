#!/bin/sh
# The five checks (zoomcrop/gates.py), run in a container of their own: the running app is
# not restarted and no job is interrupted.   sh deploy/gates.sh [--baseline | names...]
cd "$(dirname "$0")/.." || exit 1
sudo docker compose build app >/dev/null 2>&1
sudo docker compose run --rm --no-deps -T app python -m zoomcrop.gates "$@"
