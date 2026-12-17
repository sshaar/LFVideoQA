#!/usr/bin/env bash
# Print a TCP port that nothing is currently listening on.
#
# Usage: pick_free_port.sh [START] [RANGE]
#
# Why this exists: jobs used to derive their port as 8001 + SLURM_JOB_ID % 1000.
# That guarantees uniqueness only among *our own* co-scheduled jobs — the compute
# nodes are shared, so another user's process can already hold the derived port.
# vLLM then dies at startup with "OSError: [Errno 98] Address already in use",
# which looks like a random job failure and wastes the whole allocation.
#
# We still start the scan at the caller's derived port, so two of our own jobs
# begin at different offsets and rarely probe the same candidate; we just walk
# forward until we find one that is actually free.
#
# Note this is advisory, not a reservation: a port free at check time can be
# taken before the server binds it. The window is small (a scan, then vLLM's own
# bind), and it shrinks the failure mode from "collides with any long-lived
# listener on the node" to "loses a race in the next few milliseconds".
set -uo pipefail

START="${1:-8001}"
RANGE="${2:-1000}"

# 8000 is deliberately skipped by callers (a legacy fixed-port server may hold
# it); nothing here special-cases it, callers just don't pass it as START.
for (( i = 0; i < RANGE; i++ )); do
    port=$(( START + i ))
    (( port > 65535 )) && break
    if ! ss -lnt "sport = :$port" 2>/dev/null | grep -q LISTEN; then
        echo "$port"
        exit 0
    fi
done

echo "pick_free_port.sh: no free port in [$START, $(( START + RANGE )))" >&2
exit 1
