#!/bin/sh
# Runs the regression set on this server, on the uploaded videos, with the code of this
# checkout. The running app is left alone: the image is rebuilt but not restarted.
#   sh deploy/regress.sh            # every truth video that was uploaded here
#   sh deploy/regress.sh P124 V008  # only these
cd "$(dirname "$0")/.." || exit 1
sudo docker compose build app >/dev/null || exit 1
sudo docker compose run --rm -T --no-deps -v "$PWD/tests:/app/tests" -e ZC_REGRESS_DIR=/data/uploads app python tests/regress.py "$@"
