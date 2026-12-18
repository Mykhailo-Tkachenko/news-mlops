# ML service: build from the repository root, tag = commit (see scripts/build_images.sh).
FROM python:3.12-slim
WORKDIR /app
COPY services/ml/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY dags/news_cleaning.py dags/
COPY src/news_features.py src/
COPY services/ml/app.py services/ml/
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision=$GIT_COMMIT \
      org.opencontainers.image.source=https://github.com/Mykhailo-Tkachenko/news-mlops
ENV GIT_COMMIT=$GIT_COMMIT PYTHONPATH=/app/src:/app/dags PYTHONUNBUFFERED=1
WORKDIR /app/services/ml
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
