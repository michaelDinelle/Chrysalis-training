#!/usr/bin/env bash
# From the Mac: sync the dashboard to the GPU box, (re)start it there with the latest code, and tunnel it to port 8686
# on the Mac, on every interface: http://localhost:8686, and from the LAN at the Mac's address. The server itself stays
# bound to the box's loopback, so it is never on the public internet. Installs Bun on the box if needed.
#   monitor/open.sh PORT USER@HOST      (the parts of Vast's "ssh -p PORT USER@HOST" connect command)
set -euo pipefail
cd "$(dirname "$0")"
port=$1
host=$2
rsync -az --exclude node_modules -e "ssh -p $port" ./ "$host":chrysalis/monitor/
ssh -p "$port" "$host" 'export PATH=$HOME/.bun/bin:$PATH
  command -v bun > /dev/null || curl -fsSL https://bun.com/install | bash > /dev/null
  cd ~/chrysalis/monitor && bun install --frozen-lockfile > /dev/null
  old=$(ss -ltnp "sport = :8686" | grep -o "pid=[0-9]*" | cut -d= -f2 || true)
  [ -n "$old" ] && kill $old && sleep 1
  setsid -f bash -c "cd ~/chrysalis/monitor && ~/.bun/bin/bun run src/server.ts > ../runs/monitor.log 2>&1" < /dev/null > /dev/null 2>&1'
lan=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)
echo "dashboard: http://localhost:8686${lan:+, on the LAN http://$lan:8686}   (Ctrl-C closes the tunnel)"
exec ssh -p "$port" -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -N -L 0.0.0.0:8686:127.0.0.1:8686 "$host"
