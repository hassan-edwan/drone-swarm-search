#!/bin/bash
# Show the progress of the cluster runs, then push the results to the hpc-results branch (one command).
#   bash scripts/cluster/progress.sh
# Overnight, every 2 hours (asks for the SSH key passphrase once; stop with: kill %1, or log out):
#   eval "$(ssh-agent)" && ssh-add && nohup bash -c 'while true; do bash scripts/cluster/progress.sh; sleep 7200; done' > logs/progress.log 2>&1 &
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/long_status.sh"
echo; echo "=== pushing results"
bash "$HERE/push_results.sh"
