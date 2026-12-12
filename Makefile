# Lab 2 commands. Run `cp .env.example .env` and fill it in first.
-include .env
export

.PHONY: setup lint up down pull-data verify-data train register reproduce counts \
	llm-up llm-down llm-smoke index rag-eval rag-sweep llm-classify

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
