#!/usr/bin/env bash
# From the Mac: start the dashboard server on the GPU box if it isn't running, then tunnel it to http://localhost:8686.
#   monitor/open.sh PORT USER@HOST      (the parts of Vast's "ssh -p PORT USER@HOST" connect command)
set -euo pipefail
cd "$(dirname "$0")/.."
port=$1
host=$2
rsync -az -e "ssh -p $port" monitor "$host":chrysalis/
ssh -p "$port" "$host" 'cd chrysalis && (curl -s -o /dev/null -m 3 127.0.0.1:8686/api/state ||
  setsid -f bash -c "python3 monitor/server.py > runs/monitor.log 2>&1" < /dev/null > /dev/null 2>&1)'
echo "dashboard: http://localhost:8686   (Ctrl-C closes the tunnel)"
exec ssh -p "$port" -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -N -L 8686:127.0.0.1:8686 "$host"
