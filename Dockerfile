FROM python:3.12-slim

WORKDIR /app

# Dependencies first, in their own layer, so editing the code never downloads anything again. Downloads go to a
# BuildKit cache that survives a failed build, so a retry on a flaky network resumes instead of starting over.
# Longer timeout and retries for slow connections to PyPI.
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/pip \
    export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 \
    && python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
       > /tmp/requirements.txt \
    && pip install hatchling -r /tmp/requirements.txt

# The app itself: no network needed, the build backend and dependencies are already installed.
COPY src ./src
RUN pip install --no-cache-dir --no-deps --no-build-isolation .

# Data (landing files + SQLite) lives on a volume shared by the web app and the agent.
ENV RADAR_DATA_DIR=/data \
    RADAR_DB_PATH=/data/radar.db \
    PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000

CMD ["uvicorn", "radar.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
