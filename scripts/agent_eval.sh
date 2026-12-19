#!/usr/bin/env bash
# Lab 5 evidence: the ten-plus-task evaluation run four times (twice at the served temperature 0.7,
# twice at 0.0), the trace that ends on the step budget, and the refusal traces.
# Needs the Lab 4 system up (make lab4-up) and vLLM on :8000. Results in docs/evidence/agent/.
. "$(dirname "$0")/lib.sh"
mkdir -p docs/evidence/agent
curl -sf localhost:8000/v1/models >/dev/null || { echo "vLLM is not answering on :8000: make llm-up"; exit 1; }
forward ml-service 8180 8000
forward llm-service 8181 8000
forward mlflow 5002 5000
curl -sf -X POST localhost:8181/retrieve -H 'Content-Type: application/json' -d '{"query": "test", "k": 1}' >/dev/null \
  || { echo "llm-service has no /retrieve yet: rebuild and redeploy (make k8s-images k8s-deploy)"; exit 1; }
export MLFLOW_TRACKING_URI=http://localhost:5002
start=$(date +%s)

log "evaluation: 2 runs at the served temperature (0.7), 2 at 0.0"
uv run python src/agent_eval.py run --label run-a
uv run python src/agent_eval.py run --label run-b
uv run python src/agent_eval.py run --label run-c --set agent.temperature=0.0
uv run python src/agent_eval.py run --label run-d --set agent.temperature=0.0
uv run python src/agent_eval.py compare run-a run-b run-c run-d | tee docs/evidence/agent/compare.md

log "budget: predict returns a transient error on every call"
rm -rf traces/budget
uv run python src/agent.py ask --fault predict --trace-dir traces/budget \
  "Which section would the classifier give the headline 'Fed Raises Interest Rates For The Third Time'?" \
  | tee docs/evidence/agent/budget-trace.txt

log "refusals (tasks t11-t13 of run-a)"
for t in t11 t12 t13; do uv run python src/agent.py show "traces/eval-run-a/$t.jsonl"; echo; done \
  | tee docs/evidence/agent/refusal-traces.txt

echo "agent evidence done in $(( $(date +%s) - start )) s"
