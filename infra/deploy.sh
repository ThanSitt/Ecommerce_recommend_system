#!/usr/bin/env bash
# Automatic deployment. Cron runs this on the VM every 10 minutes: if main has new code and
# its tests passed, get it and rebuild the containers that changed.
#
# The VM asks GitHub, rather than GitHub logging in to the VM, so SSH stays closed to the
# internet and nothing on GitHub can run commands here.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=ThanSitt/Ecommerce_recommend_system
# The last commit deployed without errors. Not the commit checked out: if a build fails
# after the code was updated, the next check must try again.
DEPLOYED=~/.recsys-deployed

# One at a time: a rebuild may still be running at the next check.
exec 9>~/.recsys-deploy.lock
flock -n 9 || exit 0

# Never deploy from another branch left checked out by hand.
if [ "$(git branch --show-current)" != "main" ]; then
  echo "$(date) not deployed: the VM is not on the main branch"
  exit 1
fi

git fetch --quiet origin main
new=$(git rev-parse origin/main)
if [ "$new" = "$(cat "$DEPLOYED" 2>/dev/null || true)" ]; then
  exit 0
fi

# The "test" job of .github/workflows/test.yml, for exactly this commit. filter=latest: if
# the tests ran more than once, only the newest run counts. Every result must be a success
# reported by GitHub Actions itself; no result, or one still running, is not a success.
checks=$(curl -fsS "https://api.github.com/repos/$REPO/commits/$new/check-runs?check_name=test&filter=latest")
passed=$(python3 -c '
import json, sys
runs = json.load(sys.stdin)["check_runs"]
ok = bool(runs) and all(
    run["name"] == "test"
    and run["app"]["slug"] == "github-actions"
    and run["conclusion"] == "success"
    for run in runs
)
print("yes" if ok else "no")
' <<<"$checks")
if [ "$passed" != "yes" ]; then
  echo "$(date) $new: not deployed, its tests have not passed (yet)"
  exit 0
fi

echo "$(date) $new: deploying"
# --ff-only: stop instead of overwriting files changed by hand on the VM.
git merge --quiet --ff-only origin/main
# --wait: a container that does not start properly makes the deployment fail.
docker compose -f infra/docker/docker-compose.prod.yml up -d --build --wait
echo "$new" >"$DEPLOYED"
echo "$(date) $new: deployed"

# Each rebuild leaves the previous images behind.
docker image prune --force >/dev/null
