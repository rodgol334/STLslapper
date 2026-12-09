# Built by docker-compose from the repo root (so the root .dockerignore applies).
FROM python:3.12-slim

WORKDIR /server

# CPU-only PyTorch: the default wheel bundles CUDA (several GB) that this container never uses.
# Install it first, from PyTorch's CPU index, so requirements.txt finds it already satisfied.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/app/ app/
COPY server/src/ src/

EXPOSE 8000
CMD ["python", "app/main.py"]
