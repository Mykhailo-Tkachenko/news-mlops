#!/usr/bin/env bash
# Port-forwards for working with the cluster; Ctrl+C stops them.
#   ML 8180, LLM 8181, MLflow 5002, Grafana 3000, Prometheus 9090, Alertmanager 9093, Pushgateway 9091
. "$(dirname "$0")/lib.sh"
forward ml-service 8180 8000; forward llm-service 8181 8000; forward mlflow 5002 5000
forward grafana 3000 3000; forward prometheus 9090 9090; forward alertmanager 9093 9093
forward pushgateway 9091 9091
echo "forwarding: ML :8180  LLM :8181  MLflow :5002  Grafana :3000  Prometheus :9090  Alertmanager :9093"
wait
