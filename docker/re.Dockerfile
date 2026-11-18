# re environment. Build: docker build -f docker/re.Dockerfile -t memoir-re .
FROM python:3.11-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 git git-lfs curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.1.1 torchaudio==2.1.1 torchvision==0.16.1 --index-url ${TORCH_INDEX}
COPY requirements/re.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt
RUN pip install --no-cache-dir --no-build-isolation deepspeed==0.12.4 && pip install --no-cache-dir --no-deps resemble-enhance
ENV HF_HOME=/work/.cache/huggingface XDG_CACHE_HOME=/work/.cache PYTHONUNBUFFERED=1
WORKDIR /work
