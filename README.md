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

## Decisions and known limits

- **No Feast in Lab 2.** The versioned feature table lives in PostgreSQL (`features.article_features`, column `feature_version`, `event_timestamp` per article). Training/serving agreement is kept by one shared function (`token_count`) and the shared cleaning module; see design 5.3.
- **Training reads the DVC-pinned file**, not the PostgreSQL tables, so a model can be rebuilt from two ids (git commit and data hash) without a running warehouse. The tables are produced from the same file with the same cleaning function.
- **Airflow is for local use:** `SIMPLE_AUTH_MANAGER_ALL_ADMINS` is on and service ports are published on the laptop. This is not a production setup (design 6.4).
- `.env`, `.dvc/config.local`, `data/raw/*.json`, `data/interim/` and `mlruns/` are git-ignored.

## Repository layout

```text
dags/            Airflow DAG (news_etl.py), pipeline tasks (news_pipeline.py), shared cleaning (news_cleaning.py)
src/             lineage.py (data hash, commit), train.py (baselines + MLflow), reproduce.py
data/raw/        DVC-tracked raw data (pointer file only in git)
infra/           Dockerfiles and SQL for the compose stack
docs/design.md   design document
docker-compose.yml, Makefile, pyproject.toml, uv.lock
```
