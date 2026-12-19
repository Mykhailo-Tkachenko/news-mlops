# Shared helpers for the Lab 4 scripts. Sourced, not run.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
NS=news-mlops
# kubectl of the cluster's own version (1.30): a much newer kubectl breaks port-forward to it.
KUBECTL=${KUBECTL:-minikube kubectl --}
k() { $KUBECTL -n "$NS" "$@"; }
# Image tag = the code commit; "-dirty" when tracked files differ from it.
TAG=$(git rev-parse --short=12 HEAD)
COMMIT=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then TAG="$TAG-dirty"; fi
# IMAGE_TAG=<tag> deploys images already built into Minikube (set by lab4_up.sh with SKIP_BUILD=1).
TAG=${IMAGE_TAG:-$TAG}
# .env holds local credentials (never committed)
if [ -f .env ]; then set -a; . ./.env; set +a; fi
log() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
# Background port-forward that restarts if it drops and dies with the script: forward <svc> <local> <remote>
PF_PIDS=()
forward() {
  ( while true; do $KUBECTL -n "$NS" port-forward "svc/$1" "$2:$3" >/dev/null 2>&1; sleep 1; done ) &
  PF_PIDS+=($!)
  for _ in $(seq 1 60); do curl -s -o /dev/null "localhost:$2" && return 0; sleep 1; done
  echo "port-forward to $1 failed"; return 1
}
cleanup() {
  for p in "${PF_PIDS[@]:-}"; do
    [ -n "$p" ] || continue
    pkill -P "$p" 2>/dev/null || true; kill "$p" 2>/dev/null || true; wait "$p" 2>/dev/null || true
  done
}
trap cleanup EXIT
