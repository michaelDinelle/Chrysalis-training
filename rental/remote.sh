#!/usr/bin/env bash
# From the Mac: copy the checks to a rented box, run them there, copy results/ back.
# Usage: rental/remote.sh PORT USER@HOST   (the parts of Vast's "ssh -p PORT USER@HOST" connect command)
# Needs your SSH public key added to your Vast account before the instance is created.
set -euo pipefail
cd "$(dirname "$0")/.."
port=$1
host=$2
opts=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

ssh -p "$port" "${opts[@]}" "$host" 'mkdir -p chrysalis'
scp -q -r -P "$port" "${opts[@]}" bench rental "$host":chrysalis/
ssh -p "$port" "${opts[@]}" "$host" 'bash chrysalis/rental/bootstrap.sh' || echo "bootstrap failed; fetching whatever results exist"
scp -q -r -P "$port" "${opts[@]}" "$host":chrysalis/results .
echo "results/ updated. Destroy the instance in the Vast console when done: a stopped instance still bills storage."
