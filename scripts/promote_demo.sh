#!/usr/bin/env bash
# The alias is the deployment: register a second version, move `champion` to it, restart the
# Deployment, and the endpoint reports the new version with the same image. Saved to docs/evidence/.
. "$(dirname "$0")/lib.sh"
mkdir -p docs/evidence
forward mlflow 5002 5000
forward ml-service 8180 8000
export MLFLOW_TRACKING_URI=http://localhost:5002 MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
{
  echo "\$ curl /info   (before)"; curl -s localhost:8180/info; echo
  echo "image: $(k get deploy ml-service -o jsonpath='{.spec.template.spec.containers[0].image}')"
  echo; echo "\$ train a second version (C=1.0) and promote it: champion -> new, previous -> old"
  uv run python src/train.py --register --promote --C 1.0 ${ALLOW_DIRTY:+--allow-dirty} | tail -5
  uv run python src/monitoring_data.py reference
  echo; echo "\$ kubectl rollout restart deploy/ml-service"
  k rollout restart deploy/ml-service
  k rollout status deploy/ml-service --timeout=300s
} 2>&1 | tee docs/evidence/promotion.txt
cleanup; PF_PIDS=(); sleep 2
forward ml-service 8180 8000
{
  echo; echo "\$ curl /info   (after, no image rebuild)"; curl -s localhost:8180/info; echo
  echo "image: $(k get deploy ml-service -o jsonpath='{.spec.template.spec.containers[0].image}')"
} 2>&1 | tee -a docs/evidence/promotion.txt
