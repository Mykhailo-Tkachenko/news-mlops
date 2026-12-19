#!/usr/bin/env bash
# One command, from a clean clone: cluster, images, registry with a model, every component, a smoke test.
#   make lab4-up        (SKIP_BUILD=1 make lab4-up: no image build, deploy the newest built images)
#   prerequisites: Docker Desktop >= 10 GB, minikube, kubectl, uv, a filled .env
. "$(dirname "$0")/lib.sh"
START=$(date +%s)
t() { echo "   [$(( $(date +%s) - START ))s]"; }

log "1/9 Minikube"
if minikube status >/dev/null 2>&1; then
  runtime=$($KUBECTL get nodes -o jsonpath='{.items[0].status.nodeInfo.containerRuntimeVersion}')
  case "$runtime" in docker://*) ;; *)
    echo "the running cluster uses $runtime, not Docker (images are built into the node): run minikube delete, then make lab4-up"; exit 1;;
  esac
fi
minikube status >/dev/null 2>&1 || minikube start --driver=docker --container-runtime=docker --memory=6144 --cpus=4 --kubernetes-version=v1.30.0
t

log "2/9 Host services: PostgreSQL with pgvector, MinIO (DVC remote), vLLM if its image exists"
docker compose up -d postgres minio minio-init
if docker image inspect vllm-cpu:0.30.0 >/dev/null 2>&1; then
  VLLM_MODEL=$(uv run python -c "import yaml; print(yaml.safe_load(open('configs/llm.yaml'))['llm']['model'])") \
    docker compose --profile llm up -d --force-recreate vllm
else
  echo "vllm-cpu:0.30.0 not built (README, Lab 3): the LLM service will stay not ready"
fi
t

log "3/9 Python environment and the versioned data"
uv sync -q
AWS_ACCESS_KEY_ID=$MINIO_ROOT_USER AWS_SECRET_ACCESS_KEY=$MINIO_ROOT_PASSWORD uv run dvc pull -q
uv run python src/lineage.py verify
t

if [ "${SKIP_BUILD:-0}" = 1 ]; then
  # No rebuild (e.g. the Docker network is down): deploy the newest images already in the node.
  IMAGE_TAG=$(minikube ssh -- docker images news-ml-service --format '{{.Tag}}' | head -1 | tr -d '\r')
  [ -n "$IMAGE_TAG" ] || { echo "SKIP_BUILD=1 but no news-ml-service image in Minikube"; exit 1; }
  export IMAGE_TAG; TAG=$IMAGE_TAG
  log "4/9 Images: SKIP_BUILD=1, reusing the images tagged $TAG"
else
  log "4/9 Images, tag = commit $TAG"
  scripts/build_images.sh
fi
t

log "5/9 MLflow in the cluster"
scripts/deploy.sh k8s/00-namespace.yaml k8s/10-mlflow.yaml
k rollout status deploy/mlflow --timeout=300s
t

log "6/9 A registered model with alias champion, and its reference window"
forward mlflow 5002 5000
export MLFLOW_TRACKING_URI=http://localhost:5002 MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false
curl -sf localhost:5002/health >/dev/null || { echo "MLflow not reachable through port-forward"; exit 1; }
if uv run python -c "from mlflow import MlflowClient as C; C().get_model_version_by_alias('news-category-classifier','champion')" 2>/dev/null; then
  echo "champion already registered in the cluster registry"
else
  uv run python src/train.py --register --promote ${ALLOW_DIRTY:+--allow-dirty}
  uv run python src/monitoring_data.py reference
fi
t

log "7/9 Vector index for the LLM service (pgvector on the host)"
uv run python src/rag_index.py
t

log "8/9 Configuration, services, monitoring"
scripts/k8s_config.sh
scripts/deploy.sh
for d in ml-service pushgateway prometheus alertmanager grafana; do k rollout status deploy/$d --timeout=300s; done
k rollout status deploy/llm-service --timeout=180s || echo "llm-service not ready (is vLLM up? make llm-up)"
t

log "9/9 Smoke request"
forward ml-service 8180 8000
curl -sf -X POST localhost:8180/predict -H 'content-type: application/json' \
  -d '{"headline":"Senate passes the budget after a late-night vote","short_description":"The bill now goes to the president."}'
echo
k get pods,svc,cronjob
echo "lab4-up finished in $(( $(date +%s) - START )) seconds"
