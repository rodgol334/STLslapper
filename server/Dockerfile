# Built by docker-compose from the repo root (so the root .dockerignore applies).
FROM python:3.12-slim

WORKDIR /server

# Shared libraries the gmsh wheel loads at import (it is built with its GUI toolkit;
# without libgl1, `import gmsh` fails with "libGL.so.1: cannot open shared object file").
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglu1-mesa libxcursor1 libxft2 libxinerama1 libxrender1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch: the default wheel bundles CUDA (several GB) that this container never uses.
# Install it first, from PyTorch's CPU index, so requirements.txt finds it already satisfied.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/app/ app/
COPY server/src/ src/
# Model 1 weights and the sourced datasheet values (api/strength.py)
COPY models/ models/
COPY data/materials/ data/materials/

EXPOSE 8000
CMD ["python", "app/main.py"]
