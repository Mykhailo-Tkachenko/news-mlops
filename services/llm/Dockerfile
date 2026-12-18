# LLM service: build from the repository root, tag = commit (see scripts/build_images.sh).
FROM python:3.12-slim
WORKDIR /app
# CPU-only torch first, so sentence-transformers does not pull a CUDA build.
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY services/llm/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
# Bake the embedding model named in configs/llm.yaml into the image (no download at pod start).
COPY configs/llm.yaml /tmp/llm.yaml
RUN python -c "import yaml; from sentence_transformers import SentenceTransformer; \
SentenceTransformer(yaml.safe_load(open('/tmp/llm.yaml'))['embedding']['model'])"
COPY dags/news_cleaning.py dags/
COPY src/llm_common.py src/rag_index.py src/lineage.py src/
COPY data/raw/News_Category_Dataset_v3.json.dvc data/raw/
COPY services/llm/app.py services/llm/
# configs/ and prompts/ are NOT copied: they are mounted from ConfigMaps built from the same files.
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision=$GIT_COMMIT \
      org.opencontainers.image.source=https://github.com/Mykhailo-Tkachenko/news-mlops
ENV GIT_COMMIT=$GIT_COMMIT PYTHONPATH=/app/src:/app/dags PYTHONUNBUFFERED=1
WORKDIR /app/services/llm
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
