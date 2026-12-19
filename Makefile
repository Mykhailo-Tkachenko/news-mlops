# Lab 2 commands. Run `cp .env.example .env` and fill it in first.
-include .env
export

.PHONY: setup lint up down pull-data verify-data train register reproduce counts \
	llm-up llm-down llm-smoke index rag-eval rag-sweep llm-classify \
	lab4-up k8s-images k8s-deploy k8s-forward readiness-demo promote-demo drift-demo k8s-pods k8s-down \
	agent-eval agent-ask agent-show

setup:
	uv sync

lint:
	uv run ruff check .

# MinIO + PostgreSQL + MLflow + Airflow
up:
	docker compose up -d --build

down:
	docker compose down

# Restore the exact data version recorded in git from the MinIO remote.
pull-data:
	AWS_ACCESS_KEY_ID=$(MINIO_ROOT_USER) AWS_SECRET_ACCESS_KEY=$(MINIO_ROOT_PASSWORD) uv run dvc pull

# Does data/raw match the md5 in the committed .dvc file?
verify-data:
	uv run python src/lineage.py verify

# Rule baseline + TF-IDF/LogReg, logged to MLflow, nothing registered.
train:
	uv run python src/train.py

# Same, then register the model version and give it the alias `champion`.
# Refuses to run with uncommitted changes, so the commit tag stays truthful.
register:
	uv run python src/train.py --register --promote

# Rebuild the registered `champion` from its data hash and commit; exits non-zero on mismatch.
reproduce:
	AWS_ACCESS_KEY_ID=$(MINIO_ROOT_USER) AWS_SECRET_ACCESS_KEY=$(MINIO_ROOT_PASSWORD) \
		uv run python src/reproduce.py --alias champion --tolerance 0.005

# Row counts of one monthly batch in every layer: make counts MONTH=2016-10-01
counts:
	docker compose exec postgres psql -U $(POSTGRES_USER) -d warehouse -c \
		"SELECT 'raw' AS layer, count(*) FROM raw.articles WHERE batch_start='$(MONTH)' \
		 UNION ALL SELECT 'dwh', count(*) FROM dwh.articles WHERE batch_start='$(MONTH)' \
		 UNION ALL SELECT 'features', count(*) FROM features.article_features WHERE batch_start='$(MONTH)';"

# ---------- Lab 3: LLM baseline and retrieval (settings in configs/llm.yaml) ----------
LLM_MODEL = $(shell uv run python -c "import yaml; print(yaml.safe_load(open('configs/llm.yaml'))['llm']['model'])" 2>/dev/null)

# Start the local vLLM server with the model named in configs/llm.yaml (first start downloads it).
llm-up:
	VLLM_MODEL=$(LLM_MODEL) docker compose --profile llm up -d vllm

llm-down:
	docker compose --profile llm stop vllm

# One request to the server: is it up and serving the configured model?
llm-smoke:
	curl -s http://localhost:8000/v1/models | python3 -m json.tool

# Rebuild the vector index from the corpus; prints the document and chunk counts.
index:
	uv run python src/rag_index.py

# Retrieval + answer evaluation on eval/rag_questions.jsonl, one MLflow run.
rag-eval:
	uv run python src/rag_eval.py

# One parameter, three values: top_k = 1, 3, 5. Prints the README table.
rag-sweep:
	uv run python src/rag_eval.py --sweep retrieval.top_k=1,3,5

# Zero-shot LLM on the Lab 2 task, next to the champion on the same 2017 sample.
llm-classify:
	uv run python src/llm_classify.py

# ---------- Lab 4: Minikube, monitoring and drift (scripts/ has the details) ----------
# Everything from a clean clone: cluster, images, registry + model, services, monitoring, smoke request.
lab4-up:
	scripts/lab4_up.sh

# Build the three images inside Minikube, tag = the current commit.
k8s-images:
	scripts/build_images.sh

# Re-apply ConfigMaps/Secrets and every manifest with the current tag.
k8s-deploy:
	scripts/k8s_config.sh && scripts/deploy.sh

# Port-forwards: ML 8180, LLM 8181, MLflow 5002, Grafana 3000, Prometheus 9090, Alertmanager 9093.
k8s-forward:
	scripts/forward.sh

# Evidence: missing model -> not ready; promotion by alias; two drift windows and the alert.
readiness-demo:
	scripts/readiness_demo.sh
promote-demo:
	scripts/promote_demo.sh
drift-demo:
	scripts/drift_demo.sh

k8s-pods:
	kubectl -n news-mlops get pods,svc,cronjob

k8s-down:
	minikube stop

# ---------- Lab 5: the agent (settings in configs/agent.yaml) ----------
# Four evaluation runs, the budget trace and the refusal traces; needs the Lab 4 system and vLLM up.
agent-eval:
	scripts/agent_eval.sh

# One task, trace in traces/adhoc/. Needs `make k8s-forward` in another terminal.
#   make agent-ask Q="Which section would the classifier give 'Fed Raises Rates'?"
agent-ask:
	uv run python src/agent.py ask "$(Q)"

# Print a trace as a table: make agent-show TRACE=traces/eval-run-a/t09.jsonl
agent-show:
	uv run python src/agent.py show $(TRACE)
