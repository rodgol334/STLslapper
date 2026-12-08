# Built by docker-compose from the repo root (so the root .dockerignore applies).
FROM python:3.12-slim

WORKDIR /server

COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/app/ app/
COPY server/src/ src/

CMD ["python", "app/main.py"]
