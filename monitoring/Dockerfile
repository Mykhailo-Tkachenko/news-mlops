# Drift job (CronJob): build from the repository root, tag = commit.
FROM python:3.12-slim
WORKDIR /app
COPY monitoring/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY monitoring/drift_job.py monitoring/
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.revision=$GIT_COMMIT
ENV GIT_COMMIT=$GIT_COMMIT PYTHONUNBUFFERED=1
CMD ["python", "monitoring/drift_job.py"]
