# --- STAGE 1: BUILDER ---
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04 AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    DEBIAN_FRONTEND=noninteractive \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        git \
        ninja-build \
        g++ \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN python3.12 -m venv "$VIRTUAL_ENV"

# Copy layout service requirements
COPY pdf-document-layout-analysis/requirements.txt .

# Install layout service requirements (using CUDA-enabled PyTorch)
RUN uv pip install --no-cache --python "$VIRTUAL_ENV/bin/python" \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --index-strategy unsafe-best-match \
        -r requirements.txt

# Install detectron2
RUN git init /tmp/detectron2 && \
    cd /tmp/detectron2 && \
    git remote add origin https://github.com/facebookresearch/detectron2 && \
    git fetch --depth 1 origin b599f139756bd3646a26a909caf86a1a159e53a7 && \
    git checkout FETCH_HEAD && \
    uv pip install --no-cache --no-build-isolation \
        --python "$VIRTUAL_ENV/bin/python" . && \
    rm -rf /tmp/detectron2

RUN uv pip install --no-cache --python "$VIRTUAL_ENV/bin/python" pycocotools==2.0.11


# --- STAGE 2: RUNTIME ---
FROM nvidia/cuda:13.0.3-runtime-ubuntu24.04 AS runtime

ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/app/models/.cache/huggingface \
    PYTHONPATH=/app:/app/src \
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
        ocrmypdf \
        pandoc \
        pdftohtml \
        qpdf \
        tesseract-ocr-ara \
        tesseract-ocr-chi-sim \
        tesseract-ocr-deu \
        tesseract-ocr-ell \
        tesseract-ocr-fra \
        tesseract-ocr-hin \
        tesseract-ocr-kor \
        tesseract-ocr-kor-vert \
        tesseract-ocr-mya \
        tesseract-ocr-rus \
        tesseract-ocr-spa \
        tesseract-ocr-tam \
        tesseract-ocr-tha \
        tesseract-ocr-tur \
        tesseract-ocr-ukr \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the venv from builder
COPY --from=builder /app/.venv /app/.venv

# Copy layout service codebase
COPY pdf-document-layout-analysis/src /app/src
COPY pdf-document-layout-analysis/src/configuration.py /app/src/configuration.py

# Download models for layout service
RUN /app/.venv/bin/python /app/src/download_models.py

# Create pipeline runner venv and install dependencies (using CUDA 12.4 index)
WORKDIR /workspace
COPY requirements-runner.txt /workspace/requirements-runner.txt
RUN python3.12 -m venv /workspace/venv && \
    /workspace/venv/bin/pip install --no-cache-dir -r /workspace/requirements-runner.txt \
        --extra-index-url https://download.pytorch.org/whl/cu130

# Copy pipeline scripts to workspace
COPY main.py app_gradio.py /workspace/

# Accept HF_TOKEN as a build argument
ARG HF_TOKEN
ENV HF_TOKEN=$HF_TOKEN

# Pre-download Gemma-4 and CLIP models during build to populate cache
RUN if [ -n "$HF_TOKEN" ]; then \
        echo "Pre-downloading Hugging Face models..." && \
        /workspace/venv/bin/python -c " \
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
COPY start_all.sh /workspace/start_all.sh
RUN chmod +x /workspace/start_all.sh

EXPOSE 7862

ENTRYPOINT ["/workspace/start_all.sh"]
