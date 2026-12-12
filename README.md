# news-mlops

Dynamic news classification as a production ML system (KSE MLOps course project, built over five labs).

## The problem in five sentences

Newsrooms and aggregators need every incoming article routed into a category (politics, business, wellness and so on) so that readers, feeds and editors can find it. The topics and language of news change over time, so a classifier trained once degrades as new events and vocabulary appear. We build a system that ingests articles in monthly batches, trains and validates a classifier with a time-based split, serves predictions, and monitors for drift. When the monitored signal crosses a threshold, a human is alerted and decides whether to retrain and promote a new model. The goal is not a state-of-the-art model but a system that is reproducible, integrated, observed and understood end to end.

Data: HuffPost News Category Dataset (headlines, short descriptions, categories and publication dates; the dense period 2012-02 to 2017-12 is used). See `docs/design.md`.

## Quick start

```bash
cp .env.example .env         # then edit: MinIO and PostgreSQL passwords, AIRFLOW_JWT_SECRET (openssl rand -hex 32)
make setup                   # install the pinned Python environment with uv
make lint                    # ruff
make up                      # MinIO, PostgreSQL, MLflow, Airflow (docker compose)
make pull-data               # restore the versioned raw data from MinIO (see below)
make register                # train both baselines, register the model, alias champion
make reproduce               # rebuild the champion from its data hash and git commit
```

| Service | URL |
|---|---|
| MLflow (tracking + registry) | http://localhost:5001 (host port 5001, because macOS uses 5000 for AirPlay) |
| Airflow | http://localhost:8080 |
| MinIO console | http://localhost:9001 |

## Lab 2: data pipelines, versioning, baseline and MLflow

### Data versioning (DVC)

- **Remote type:** S3-compatible object storage, the MinIO container from `docker-compose.yml`: remote `minio` = `s3://dvc` at `http://localhost:9000` (see `.dvc/config`, committed). The credentials are **not** committed: they live in `.dvc/config.local` (git-ignored) or in the environment.
- **What is versioned:** `data/raw/News_Category_Dataset_v3.json` (87,295,572 bytes, 83 MB). It is small enough to use whole, so there is no sampling. Git holds only the pointer `data/raw/News_Category_Dataset_v3.json.dvc`.
- **Data version id (checksum):** md5 `bcd4791916daeac3fa5dc76786dd8bd5`.
- **Exact pull command on a clean clone:**

```bash
git clone https://github.com/Mykhailo-Tkachenko/news-mlops.git && cd news-mlops
cp .env.example .env            # fill in the MinIO credentials
make setup && make up           # starts MinIO, which holds the dvc bucket
make pull-data                  # = AWS_ACCESS_KEY_ID=$MINIO_ROOT_USER AWS_SECRET_ACCESS_KEY=$MINIO_ROOT_PASSWORD uv run dvc pull
make verify-data                # prints the md5 recorded in git and the md5 of the file on disk, they must match
```

The remote is the MinIO on your own machine, so a clean clone pulls from it as long as its volume holds the data. After `docker compose down -v` the bucket is empty and you restore it with `uv run dvc push` from a machine that still has the file.

### Airflow pipeline (`dags/news_etl.py`, logic in `dags/news_pipeline.py`)

DAG `news_etl`: `extract >> validate >> transform >> load >> build_features >> quality_check`. One run is one calendar month of articles.

- **Interval, not wall clock.** The batch is chosen from `data_interval_start` only; nothing calls `now()`. Airflow 3 no longer creates data intervals for a plain `@monthly`/`@daily` string, so the DAG uses `CronDataIntervalTimetable("@monthly", timezone="UTC")` **and** reads `data_interval_start` in every task.
- **Idempotent.** `load` deletes the month from `raw.articles` and `dwh.articles` and inserts it again in one transaction, `build_features` does the same for the feature table, and the interim files are overwritten. Running the same interval twice gives the same row counts.
- **Quality gate.** `quality_check` fails the task (and marks the month `failed` in `dwh.batch_status`) on: unknown category, fewer than 1,500 rows, empty headline, dates outside the interval, duplicate article ids, or feature rows that do not match warehouse rows. `validate` also fails earlier on a missing column. Consumers read only months with status `passed`.
- **Deliberately broken batches.** The DAG has a parameter `fault` with values `none`, `unknown_category` (5% of rows get the category `BREAKING NEWS`), `few_rows` (10% of the month) and `missing_column` (headline dropped).
- **Tables** (PostgreSQL database `warehouse`): `raw.articles`, `dwh.articles`, `dwh.batch_status`, `features.article_features` (with `feature_version`, currently `v1`).
- **Privacy.** `authors` is dropped in `extract`, so it never reaches interim files, the warehouse or MLflow.

Run a month (Airflow 3 backfill; the flags are those of `airflow backfill create --help`, if they differ trigger the same interval from the UI):

```bash
docker compose exec airflow-scheduler airflow backfill create --dag-id news_etl \
  --from-date 2016-10-01 --to-date 2016-10-31 --reprocess-behavior completed
make counts MONTH=2016-10-01       # row counts in raw, dwh and features

# the broken batch, which must end in a failed quality_check:
docker compose exec airflow-scheduler airflow backfill create --dag-id news_etl \
  --from-date 2016-10-01 --to-date 2016-10-31 --reprocess-behavior completed \
  --dag-run-conf '{"fault": "unknown_category"}'
```

A rerun of an interval keeps the `conf` of the earlier run. After a broken batch, restore the month with an explicit `--dag-run-conf '{"fault": "none"}'`; without it the rerun fails the gate again (seen in my own runs). After that restore the month is `passed` again with the same counts (2757 / 2754 / 2754).

**Evidence (my own runs, October 2016, two backfills of the same interval):**

```text
Run 1 (`make counts MONTH=2016-10-01`):

  layer   | count 
----------+-------
 raw      |  2757
 dwh      |  2754
 features |  2754
(3 rows)
Run 2, the same interval again (identical numbers):

  layer   | count 
----------+-------
 raw      |  2757
 dwh      |  2754
 features |  2754
(3 rows)
```

The broken batch (`fault=unknown_category`, October 2016) marks the month as failed in `dwh.batch_status`:

```text
 batch_start | status | rows_dwh |               problems
-------------+--------+----------+--------------------------------------
 2016-10-01  | failed |     2754 | unknown categories ['BREAKING NEWS']
```

| Evidence | File |
|---|---|
| Run graph of a successful run | `docs/img/run-graph-success.png` |
| Failed `quality_check` task on the broken batch (log shows the reason) | `docs/img/quality-gate-failed.png` |

### Baselines and a leakage-free split (`src/train.py`)

- **Split by time, never random.** Train 2012-02 to 2016-09 (153,535 rows), validation 2016-10 to 2016-12 (8,046), test 2017 (29,845). Rows are cleaned with the same function as in the Airflow `transform` task (`dags/news_cleaning.py`), including a global duplicate removal by link and by headline + description, so one article cannot sit on both sides of the split. TF-IDF is fitted on the training period only.
- **Rule baseline:** always predict the most frequent training class (POLITICS).
- **Trained model:** TF-IDF (word 1-2 grams, `min_df` 3, 100,000 features) on headline + description, and class-weighted logistic regression (C = 5). The hyperparameters were set once and not tuned: in this lab quality earns nothing, the pipeline does.

| Model | Val macro-F1 | Val accuracy | Test macro-F1 | Test accuracy |
|---|---|---|---|---|
| Rule: majority class | 0.0029 | 0.0419 | 0.0033 | 0.0481 |
| TF-IDF + logistic regression | 0.4267 | 0.6217 | 0.3762 | 0.5862 |

Numbers from `make register` (MLflow experiment `news-category-baselines`, scikit-learn 1.10.0, pandas 3.1.2, Python 3.12).

The trained model clearly beats the rule (a rule that answers one of 33 classes cannot score on macro-F1). Its score also drops by 0.05 from validation to the 2017 hold-out, the first sign of the drift the rest of the project is about.

### MLflow tracking and registry

`make up` starts the tracking server with PostgreSQL as the backend store and MinIO (`s3://mlflow/`, served through the server's artifact proxy) as the artifact store. Set `MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD=false` (it is in `.env.example`).

- Every run (`rule_majority_class`, `tfidf_logreg`) logs its parameters, validation and test metrics, a data summary, and the tags **`data_hash`** (DVC md5, checked against the file on disk before training) and **`git_commit`** (plus `git_dirty`).
- `make register` also registers the model as `news-category-classifier`, copies `data_hash`, `git_commit` and `run_id` to **version tags**, and sets the alias **`champion`**. It refuses to register with uncommitted changes, so the commit tag always describes the code.
- Experiment: `news-category-baselines`.

| Evidence | File |
|---|---|
| Runs table with params, metrics, `data_hash` and `git_commit` | `docs/img/mlflow-runs.png` |
| Registered version with both tags and the alias `champion` | `docs/img/mlflow-registry.png` |

### One command reproduces a registered model

```bash
make reproduce
```

It reads the tags of the version behind `champion`, checks out that commit in a temporary git worktree, verifies that the commit's `.dvc` file holds the registered `data_hash`, runs `dvc pull` there, trains with that commit's own `src/train.py`, logs the run with the tag `reproduces=<original run id>`, and compares validation and test macro-F1 with the registered run. **Tolerance: 0.005 absolute** on each; the exit code is 0 only if both are within it. Training is deterministic (no random initialization, lbfgs solver), so the difference seen here is 0.0000; the tolerance leaves room for a different scikit-learn or CPU.

Output of `make reproduce` for registered version 1 (git commit `01c68004a05e91e3186e7c3ac30d48808a4bd2c4`, data hash `bcd4791916daeac3fa5dc76786dd8bd5`):

```text
| metric | registered run ece7ba72 | reproduced | difference | within 0.005 |
|---|---|---|---|---|
| val_macro_f1 | 0.4267 | 0.4267 | 0.0000 | yes |
| test_macro_f1 | 0.3762 | 0.3762 | 0.0000 | yes |

REPRODUCED
```

The reproduced run is logged in MLflow with the tag `reproduces=ece7ba7278fa4b2a95c4f926121984a8`.

## Lab 3: LLM baseline and retrieval

The LLM component is treated like the Lab 2 model: versioned configuration, tracked runs, an evaluation set, lineage. Design: `docs/design.md` sections 5.1, 5.3, 5.4, 6.1 (retrieval pipeline diagram), 6.3, 6.7, 7.2.

- **Job of the LLM.** (1) The Lab 2 task done by an LLM: zero-shot category prediction, same 33 labels, same metric. (2) Question answering over the project's own corpus with retrieval.
- **Corpus.** Cleaned HuffPost articles of October 2016 (headline + description), from the DVC-versioned raw file through the shared cleaning function: **2,754 documents, 2,755 chunks**. Public dataset.
- **One configuration file:** `configs/llm.yaml` holds the LLM server URL and model, temperature, max tokens, chunk size, overlap, embedding model, top-k, the sample size and the prompt paths. Code has no copies of these values; `--set key=value` overrides one value for an experiment and the override is logged.
- **Prompts are files:** `prompts/classify_v1.txt`, `prompts/rag_answer_v1.txt`, `prompts/judge_v1.txt`. Every run logs the sha256 (first 12 characters) of each prompt it used (`prompt_*_hash`), of the evaluation set and of the config file. Editing a prompt gives a new hash on the next run; old runs keep theirs and the prompt file as an artifact.
- **Inference: local vLLM** (OpenAI-compatible server) in Docker on the laptop CPU, model Qwen2.5-0.5B-Instruct. No API key. The code only knows the URL and model name from the config, so an API is a config change.
- **Vector index: pgvector** in the PostgreSQL that already runs (image `pgvector/pgvector:pg16`), tables `rag.chunks` and `rag.indexes`. Embeddings: sentence-transformers `all-MiniLM-L6-v2` on CPU.

### Run it

```bash
# once: build the vLLM CPU image on this Mac (the published ARM images exit with code 132 on Apple Silicon)
git clone --depth 1 --branch v0.30.0 https://github.com/vllm-project/vllm.git ~/vllm-src
cd ~/vllm-src && docker build -f docker/Dockerfile.cpu --target vllm-openai -t vllm-cpu:0.30.0 . && cd -

make up            # MinIO, PostgreSQL with pgvector, MLflow, Airflow
make llm-up        # vLLM with the model named in configs/llm.yaml (first start downloads it)
make llm-smoke     # the server answers and lists the model
make index         # corpus -> chunks -> embeddings -> pgvector; prints the counts
make llm-classify  # LLM baseline on the Lab 2 task, next to the champion on the same sample
make rag-sweep     # retrieval + answers for top_k = 1, 3, 5, one MLflow run each, prints the table
```

`make index` is idempotent: it deletes and rewrites the rows of its index id (a hash of data version, corpus window, chunking and embedding model) in one transaction. Expected output:

```text
index_id=3e6510ad3867  embedding=sentence-transformers/all-MiniLM-L6-v2  dim=384
documents: 2754
chunks:    2755
```

### Evaluation set

`eval/rag_questions.jsonl`: 36 questions, each with the relevant article id and a reference answer. The questions were drafted with an LLM (Claude) from the corpus and then read and checked by me. They describe the article by its properties instead of quoting it (no four-word sequence of the target headline appears in any question), so retrieval cannot win by string overlap.

### Results

LLM baseline on the Lab 2 task (200 random articles of the 2017 hold-out, seed 42; macro-F1 over the classes present in the sample):

<<PASTE the table printed by `make llm-classify`>>

Retrieval and answers, **one parameter varied: top-k** (everything else as in `configs/llm.yaml`; hit rates are computed to depth 10 in every run, so they repeat; what changes with k is what the LLM sees, hit@top_k, the answer metric, tokens and latency):

<<PASTE the table printed by `make rag-sweep`>>

Answer metric: share of answers judged CORRECT by the LLM judge (`prompts/judge_v1.txt`) against the reference answer. The judge is the same 0.5B model, so I checked it by hand: <<N of 10 verdicts agreed with mine>> (column `human_correct` in `per_question.csv` of the top-k 5 run).

### Cost and latency

Every run logs tokens in and out as reported by the server, p50 and p95 latency over all its calls (36 answers and 36 judge calls; 200 calls for the classifier), the latency of the first, cold call, and the compute time. Money cost is 0 USD: inference runs on the laptop. Numbers per run are in the tables above and in MLflow. Inference choice and its costs: design 6.3 and 6.7.

| Evidence | File |
|---|---|
| MLflow runs of the sweep with prompt hashes, hit rate, MRR, judge accuracy, latency | `docs/img/mlflow-rag-runs.png` |
| LLM baseline next to the Lab 2 models in `news-category-baselines` | `docs/img/mlflow-llm-baseline.png` |

## Maturity scorecard

| Property | Evidence a reviewer checks | Added in |
|---|---|---|
| Repository reproducible from a clean clone | CI is green; `make setup` and `make lint` succeed on a fresh clone | Lab 1 |
| Design document exists and is current | `docs/design.md` follows the template, every section filled or marked as an assumption | Lab 1 |
| Data versioned | `data/raw/*.dvc` and `.dvc/config` are committed (no credentials); `make pull-data && make verify-data` restores md5 `bcd4791916daeac3fa5dc76786dd8bd5` from a clean clone | Lab 2 |
| Pipeline idempotent | `dags/news_etl.py`: the same interval run twice gives identical row counts in raw, dwh and features (counts pasted above); batch comes from `data_interval_start` | Lab 2 |
| Quality gate present | `quality_check` fails the run on the broken batch (`fault=unknown_category`), screenshot `docs/img/quality-gate-failed.png` | Lab 2 |
| Experiments tracked | MLflow runs of both baselines with params, metrics, `data_hash` and `git_commit`, `docs/img/mlflow-runs.png` | Lab 2 |
| Model registered with lineage | `news-category-classifier` version tagged with data hash and commit, alias `champion`; `make reproduce` rebuilds it within 0.005 macro-F1 | Lab 2 |
| LLM component evaluated | `make rag-sweep`: 36-question set, hit rate at 1/3/5/10, MRR and judge accuracy logged as MLflow runs (experiment `news-llm-rag`); LLM baseline macro-F1 next to the Lab 2 model | Lab 3 |
| Prompts versioned | `prompts/*.txt`; `prompt_*_hash` param on every LLM run, prompt files logged as artifacts | Lab 3 |
| Cost and latency recorded | `llm_tokens_in/out`, `llm_cost_usd` (0, local), `llm_compute_s`, `llm_latency_p50_s`, `llm_latency_p95_s`, `llm_latency_first_call_s` on every run | Lab 3 |

## Decisions and known limits

- **No Feast in Lab 2.** The versioned feature table lives in PostgreSQL (`features.article_features`, column `feature_version`, `event_timestamp` per article). Training/serving agreement is kept by one shared function (`token_count`) and the shared cleaning module; see design 5.3.
- **Training reads the DVC-pinned file**, not the PostgreSQL tables, so a model can be rebuilt from two ids (git commit and data hash) without a running warehouse. The tables are produced from the same file with the same cleaning function.
- **Airflow is for local use:** `SIMPLE_AUTH_MANAGER_ALL_ADMINS` is on and service ports are published on the laptop. This is not a production setup (design 6.4).
- `.env`, `.dvc/config.local`, `data/raw/*.json`, `data/interim/` and `mlruns/` are git-ignored.

## Repository layout

```text
dags/            Airflow DAG (news_etl.py), pipeline tasks (news_pipeline.py), shared cleaning (news_cleaning.py)
src/             lineage.py (data hash, commit), train.py (baselines + MLflow), reproduce.py,
                 llm_common.py, rag_index.py (make index), rag_eval.py (make rag-eval/rag-sweep), llm_classify.py
configs/llm.yaml all Lab 3 settings
prompts/         versioned prompt files
eval/            evaluation set
data/raw/        DVC-tracked raw data (pointer file only in git)
infra/           Dockerfiles and SQL for the compose stack
docs/design.md   design document
docker-compose.yml, Makefile, pyproject.toml, uv.lock
```
