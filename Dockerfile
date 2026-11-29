# concierge: the package plus its pinned dependencies, nothing else.
# Renovate tracks the FROM tag below and the pins in pyproject.toml.
FROM python:3.13.18-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml README.md ./
COPY concierge/ ./concierge/
RUN pip install --no-cache-dir .

# Unprivileged: binds 8080, reads only the mounted config.
USER 65534:65534
EXPOSE 8080

CMD ["python", "-m", "concierge", "--config", "/app/config.yml"]
