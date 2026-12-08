#!/bin/sh
# Switch the machine off when nobody has used the app for an hour and nothing is being
# analysed or rendered, so a rented server is not billed while idle. Run it from root's
# crontab every ten minutes (see docs/hosting.md). Start the machine again from the
# cloud console when it is needed.
LIMIT=${1:-3600}
state=$(curl -fsS --max-time 10 http://127.0.0.1:8756/api/idle) || exit 0   # app not up: do nothing
idle=$(printf '%s' "$state" | sed -n 's/.*"idle_s":\([0-9]*\).*/\1/p')
case "$state" in *'"busy":true'*) exit 0 ;; esac
# the machine itself must have been up that long too, or it would go down right after a start
up=$(cut -d. -f1 /proc/uptime)
if [ "${idle:-0}" -ge "$LIMIT" ] && [ "$up" -ge "$LIMIT" ]; then
    logger "zoomcrop: idle for ${idle}s, shutting down"
    /sbin/shutdown -h now
fi
