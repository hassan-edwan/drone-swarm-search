#!/bin/bash
# One command on the cluster: get the latest code, show how the runs are going, push their results.
#   bash scripts/cluster/sync.sh
# 1. pulls the code branch (fast-forward only: never touches results, which git does not track);
# 2. shows every run's progress (long_status.sh);
# 3. pushes logs and result tables (no weights) to the hpc-results branch (push_results.sh).
# The SSH key is unlocked once for all three (asks for the passphrase if it is not already).
set -uo pipefail
BRANCH=${CODE_BRANCH:-claude/amazing-sagan-94egt2}
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.." || exit 1
if ! ssh-add -l >/dev/null 2>&1; then
  eval "$(ssh-agent -s)" >/dev/null && ssh-add || { echo "could not unlock the SSH key" >&2; exit 1; }
  trap 'ssh-agent -k >/dev/null 2>&1' EXIT
fi
echo "=== code: $BRANCH"
git fetch -q origin "$BRANCH" && git merge --ff-only -q FETCH_HEAD && git log -1 --format='now at %h %s' \
  || echo "WARNING: could not update the code (local changes or another branch checked out?); carrying on"
git branch -q -u "origin/$BRANCH" 2>/dev/null || true
echo
bash "$HERE/long_status.sh"
echo; echo "=== pushing results"
bash "$HERE/push_results.sh"
