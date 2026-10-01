#!/usr/bin/env bash
# From the Mac: set up a rented box. Copies the repo (minus what git ignores), installs the venv and runs the
# first-session checks (rental/bootstrap.sh), then copies results/ back.
# Usage: rental/remote.sh PORT USER@HOST   (the parts of Vast's "ssh -p PORT USER@HOST" connect command)
# Needs your SSH public key added to your Vast account before the instance is created.
set -euo pipefail
cd "$(dirname "$0")/.."
port=$1
host=$2
opts=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

ssh -p "$port" "${opts[@]}" "$host" 'command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null)'
rsync -az --exclude .git --exclude-from=.gitignore -e "ssh -p $port ${opts[*]}" ./ "$host":chrysalis/
ssh -p "$port" "${opts[@]}" "$host" 'bash chrysalis/rental/bootstrap.sh' || echo "bootstrap failed; fetching whatever results exist"
scp -q -r -P "$port" "${opts[@]}" "$host":chrysalis/results .
echo "results/ updated. Destroy the instance in the Vast console when done: a stopped instance still bills storage."
