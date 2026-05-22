FROM nvidia/cuda:13.0.3-runtime-ubuntu24.04

ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/app/models/.cache/huggingface \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_VERBOSITY=error \
    TRANSFORMERS_NO_ADVISORY_WARNINGS=1 \
    DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        ffmpeg \
        libgomp1 \
        libsm6 \
        libxext6 \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install
COPY requirements-runner.txt /app/requirements-runner.txt
RUN python3.12 -m venv /app/.venv && \
    /app/.venv/bin/pip install --no-cache-dir -U pip setuptools wheel && \
    /app/.venv/bin/pip install --no-cache-dir -r /app/requirements-runner.txt \
        --extra-index-url https://download.pytorch.org/whl/cu130

# Copy application files
COPY main.py app_gradio.py /app/
COPY DocLayout-YOLO-DocLayNet-from_scratch /app/DocLayout-YOLO-DocLayNet-from_scratch/

# Accept HF_TOKEN as a build argument
ARG HF_TOKEN
ENV HF_TOKEN=$HF_TOKEN

# Pre-download Gemma-4 and CLIP models during build to populate cache
RUN if [ -n "$HF_TOKEN" ]; then \
        echo "Pre-downloading Hugging Face models..." && \
        /app/.venv/bin/python -c " \
import os; \
from transformers import AutoProcessor, AutoModelForImageTextToText, CLIPModel, CLIPProcessor; \
print('Downloading google/gemma-4-E2B-it...'); \
AutoModelForImageTextToText.from_pretrained('google/gemma-4-E2B-it', token=os.environ.get('HF_TOKEN'), low_cpu_mem_usage=True); \
AutoProcessor.from_pretrained('google/gemma-4-E2B-it', token=os.environ.get('HF_TOKEN')); \
print('Downloading openai/clip-vit-base-patch32...'); \
CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); \
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32'); \
" ; \
    else \
        echo "Warning: HF_TOKEN build argument not provided. Models will be downloaded at runtime." ; \
    fi

# Copy startup script
COPY start_all.sh /app/start_all.sh
RUN chmod +x /app/start_all.sh

EXPOSE 7862

ENTRYPOINT ["/app/start_all.sh"]
