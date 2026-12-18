#!/usr/bin/env bash
# ConfigMaps and Secrets built from the repository files and .env, so each setting has one copy.
#   configs/llm.yaml + prompts/   -> ConfigMaps llm-files, llm-prompts (the Lab 3 config file itself)
#   k8s/monitoring/grafana/       -> Grafana provisioning
#   .env                          -> Secrets llm-secrets, alertmanager-config (never in git)
. "$(dirname "$0")/lib.sh"
apply() { $KUBECTL -n "$NS" "$@" --dry-run=client -o yaml | $KUBECTL apply -f -; }
apply create configmap llm-files --from-file=configs/llm.yaml
apply create configmap llm-prompts --from-file=prompts/
apply create configmap grafana-datasources --from-file=k8s/monitoring/grafana/datasource.yml
apply create configmap grafana-providers --from-file=k8s/monitoring/grafana/dashboards.yml
apply create configmap grafana-dashboards --from-file=k8s/monitoring/grafana/news-dashboard.json
apply create secret generic llm-secrets \
  --from-literal=POSTGRES_USER="${POSTGRES_USER:-postgres}" \
  --from-literal=POSTGRES_PASSWORD="${POSTGRES_PASSWORD:?set POSTGRES_PASSWORD in .env}" \
  --from-literal=LLM_API_KEY="${LLM_API_KEY:-}"
if [ -n "${TELEGRAM_BOT_TOKEN:-}" ] && [ -n "${TELEGRAM_CHAT_ID:-}" ]; then
  receiver="    telegram_configs:
      - bot_token: '${TELEGRAM_BOT_TOKEN}'
        chat_id: ${TELEGRAM_CHAT_ID}
        send_resolved: true"
else
  echo "WARNING: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not in .env: alerts will not reach a person"
  receiver=""
fi
cat > /tmp/alertmanager.yml <<YAML
route:
  receiver: on-call
  group_by: [alertname]
  group_wait: 10s
  group_interval: 1m
  repeat_interval: 4h
receivers:
  - name: on-call
$receiver
YAML
apply create secret generic alertmanager-config --from-file=alertmanager.yml=/tmp/alertmanager.yml
rm -f /tmp/alertmanager.yml
