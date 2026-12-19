#!/usr/bin/env bash
# Two monitoring windows: unchanged rows, then the injected shift. Waits for the scheduled CronJob
# runs (every 5 minutes), never runs the job by hand. Saved to docs/evidence/drift.txt.
. "$(dirname "$0")/lib.sh"
mkdir -p docs/evidence
forward ml-service 8180 8000
forward pushgateway 9091 9091
forward alertmanager 9093 9093
wait_for_job() {   # until the scheduled drift job pushes after $1 (epoch seconds)
  echo "waiting for the scheduled drift job (every 5 min)..."
  local tries=0
  while true; do
    tries=$((tries + 1)); [ $tries -gt 45 ] && { echo "no drift job push in 15 minutes: check kubectl -n news-mlops get jobs"; exit 1; }
    last=$(curl -s localhost:9091/metrics | uv run python -c "import sys; v=[float(l.split()[-1]) for l in sys.stdin if l.startswith('news_drift_job_last_run_timestamp')]; print(int(v[0]) if v else 0)")
    [ -n "$last" ] && [ "$last" -gt "$1" ] && break
    sleep 20
  done
}
show() { curl -s localhost:9091/metrics | grep -E '^news_(drift_score|drift_share|window_rows|quality_macro_f1)' ; }
{
  echo "== window 1: 300 unchanged rows"
  uv run python scripts/replay.py --url http://localhost:8180 --mode baseline --n 300
  t1=$(date +%s); wait_for_job "$t1"; show
  echo; echo "== window 2: 300 rows, short description removed in 40% of them"
  uv run python scripts/replay.py --url http://localhost:8180 --mode shift --n 300 --fraction 0.4
  t2=$(date +%s); wait_for_job "$t2"; show
  echo; echo "== alerts in Alertmanager (after Prometheus evaluates, ~30 s)"; sleep 45
  curl -s localhost:9093/api/v2/alerts | uv run python -c "import json,sys; [print(a['labels']['alertname'], a['status']['state'], a['annotations'].get('summary','')) for a in json.load(sys.stdin)]"
} 2>&1 | tee docs/evidence/drift.txt
