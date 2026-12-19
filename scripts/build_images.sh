#!/usr/bin/env bash
# Build the three images inside Minikube's Docker, tagged with the code commit.
#   scripts/build_images.sh
#   BUILD_ON_HOST=1 scripts/build_images.sh   # build with the laptop's Docker, then minikube image load
#                                             # (when the Minikube node cannot reach Docker Hub / PyPI)
. "$(dirname "$0")/lib.sh"
if [ "${BUILD_ON_HOST:-0}" = 1 ]; then
  echo "building with the host Docker, then loading each image into Minikube"
else
  eval "$(minikube docker-env)"
fi
for spec in "news-ml-service:services/ml/Dockerfile" "news-llm-service:services/llm/Dockerfile" \
            "news-drift-job:monitoring/Dockerfile"; do
  name=${spec%%:*}; file=${spec#*:}
  log "build $name:$TAG"
  docker build -q -t "$name:$TAG" -f "$file" --build-arg GIT_COMMIT="$COMMIT" .
  if [ "${BUILD_ON_HOST:-0}" = 1 ]; then minikube image load "$name:$TAG"; fi
done
if [ "${BUILD_ON_HOST:-0}" = 1 ]; then
  minikube image ls | grep -E "news-.*:$TAG"
else
  docker images --format '{{.Repository}}:{{.Tag}}  {{.Size}}' | grep -E "^news-.*:$TAG"
fi
