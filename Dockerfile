FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    bash \
    patch \
    && rm -rf /var/lib/apt/lists/*

# Non-root sandbox user for isolated agent execution
RUN useradd -m -u 10001 -s /bin/bash agent

WORKDIR /workspace
COPY requirements.txt /opt/grader/requirements.txt
RUN pip install --no-cache-dir -r /opt/grader/requirements.txt

COPY agentgym_rl /opt/grader/agentgym_rl
COPY tasks /opt/grader/tasks
RUN chmod -R a-w /opt/grader

USER agent
CMD ["pytest", "-q", "/opt/grader/tasks"]
