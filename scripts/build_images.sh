#!/usr/bin/env bash
# Build the three images inside Minikube's Docker, tagged with the code commit.
#   scripts/build_images.sh
. "$(dirname "$0")/lib.sh"
eval "$(minikube docker-env)"
for spec in "news-ml-service:services/ml/Dockerfile" "news-llm-service:services/llm/Dockerfile" \
            "news-drift-job:monitoring/Dockerfile"; do
  name=${spec%%:*}; file=${spec#*:}
  log "build $name:$TAG"
  docker build -q -t "$name:$TAG" -f "$file" --build-arg GIT_COMMIT="$COMMIT" .
done
docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | grep -E "^news-.*:$TAG"
