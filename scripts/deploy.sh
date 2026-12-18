#!/usr/bin/env bash
# Apply every manifest with the image tag of this commit.
#   scripts/deploy.sh [manifest ...]     (default: all of k8s/)
. "$(dirname "$0")/lib.sh"
files=("$@")
[ ${#files[@]} -eq 0 ] && files=(k8s/*.yaml k8s/monitoring/*.yaml)
for f in "${files[@]}"; do
  sed "s/__TAG__/$TAG/g" "$f" | $KUBECTL apply -f -
done
