# Shared helpers for the Lab 4 scripts. Sourced, not run.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
NS=news-mlops
KUBECTL=${KUBECTL:-kubectl}
command -v "$KUBECTL" >/dev/null || KUBECTL="minikube kubectl --"
k() { $KUBECTL -n "$NS" "$@"; }
# Image tag = the code commit; "-dirty" when tracked files differ from it.
TAG=$(git rev-parse --short=12 HEAD)
COMMIT=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then TAG="$TAG-dirty"; fi
# .env holds local credentials (never committed)
if [ -f .env ]; then set -a; . ./.env; set +a; fi
log() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
# Background port-forward that dies with the script: forward <svc> <local> <remote>
PF_PIDS=()
forward() {
  $KUBECTL -n "$NS" port-forward "svc/$1" "$2:$3" >/dev/null 2>&1 &
  PF_PIDS+=($!)
  for _ in $(seq 1 30); do nc -z localhost "$2" 2>/dev/null && return 0; sleep 1; done
  echo "port-forward to $1 failed"; return 1
}
cleanup() { for p in "${PF_PIDS[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT
