#!/usr/bin/env bash
# The model artifact is absent at start-up -> the pod must not receive traffic.
# Points the Deployment at an alias that does not exist, shows the pod never becomes ready while the
# old pod keeps serving, then rolls back. Output saved to docs/evidence/readiness.txt.
. "$(dirname "$0")/lib.sh"
mkdir -p docs/evidence
{
  echo "\$ kubectl set env deploy/ml-service MODEL_ALIAS=does-not-exist"
  k set env deploy/ml-service MODEL_ALIAS=does-not-exist
  sleep 45
  echo; echo "\$ kubectl get pods -l app=ml-service"; k get pods -l app=ml-service
  new=$(k get pods -l app=ml-service --sort-by=.metadata.creationTimestamp -o name | tail -1)
  echo; echo "\$ kubectl describe $new  (events)"; k describe "$new" | sed -n '/^Events:/,$p' | tail -8
  echo; echo "\$ kubectl logs $new | tail -2"; k logs "$new" | tail -2
  echo; echo "\$ kubectl get endpoints ml-service   (only the ready pod receives traffic)"; k get endpoints ml-service
  echo; echo "\$ kubectl rollout undo deploy/ml-service"; k rollout undo deploy/ml-service
  k rollout status deploy/ml-service --timeout=180s
  k get pods -l app=ml-service
} 2>&1 | tee docs/evidence/readiness.txt
