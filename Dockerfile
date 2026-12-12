ARG DEBIAN_FRONTEND=noninteractive
ARG UNLIMITED_OCR_REF=c7ade8c686d8f026c2db43b58320e0a1e39e4064

# GPU image: baidu/Unlimited-OCR-2 on the SGLang build that Baidu ships with the model.
# CUDA 13.0 matches torch 2.13.0 (nvidia-cuda-runtime 13.0.x) and needs an NVIDIA
# driver >= 580. torch ships kernels for sm_75 and newer: Pascal cards (Tesla P40,
# sm_61) cannot run this image.
FROM nvidia/cuda:13.0.2-cudnn-devel-ubuntu24.04 AS gpu

ARG DEBIAN_FRONTEND
ARG UOCR2_MODEL_REV=0480966938291445591f69f08a13b041c073a96a
ARG SGLANG_WHEEL=sglang-0.5.20.dev13+g75b9b06b02-py3-none-any.whl
ARG SGLANG_WHEEL_URLNAME=sglang-0.5.20.dev13%2Bg75b9b06b02-py3-none-any.whl
ARG SGLANG_WHEEL_SHA256=576c71dab3cacad843f6870739494e13b2e8169a69cc038f84395d6503e801ea
ARG UV_VERSION=0.12.5

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/huggingface \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgl1 \
    libglib2.0-0 \
    libnuma1 \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
  && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv \
  && /opt/venv/bin/pip install --no-cache-dir "uv==${UV_VERSION}"

COPY constraints/gpu.txt /tmp/constraints.txt
RUN curl -fsSL -o "/tmp/${SGLANG_WHEEL}" \
      "https://huggingface.co/baidu/Unlimited-OCR-2/resolve/${UOCR2_MODEL_REV}/wheel/${SGLANG_WHEEL_URLNAME}" \
  && echo "${SGLANG_WHEEL_SHA256}  /tmp/${SGLANG_WHEEL}" | sha256sum -c - \
  && uv pip install --python /opt/venv/bin/python -c /tmp/constraints.txt \
       "/tmp/${SGLANG_WHEEL}" pymupdf==1.27.2.2 fastokens==0.3.2 \
  && rm -f "/tmp/${SGLANG_WHEEL}" /tmp/constraints.txt

# Two patches, see scripts/patch_sglang.py: Baidu's model build holds two language
# towers at once and runs out of memory on 12 GB cards
# (https://github.com/baidu/Unlimited-OCR/issues/116), and the periodic-tail stop
# ends the whole window instead of the page. The check runs the patched stop on the CPU.
COPY scripts/patch_sglang.py scripts/check_patched_sglang.py /tmp/
RUN python /tmp/patch_sglang.py && CUDA_VISIBLE_DEVICES= python /tmp/check_patched_sglang.py \
  && rm -f /tmp/patch_sglang.py /tmp/check_patched_sglang.py

COPY scripts/entrypoint.sh /usr/local/bin/unlimited-ocr
COPY scripts/gpu_infer.py /usr/local/bin/unlimited-ocr-gpu
COPY scripts/pdf_raster.py /usr/local/bin/pdf_raster.py
COPY scripts/loop_guard.py /usr/local/bin/loop_guard.py
RUN chmod +x /usr/local/bin/unlimited-ocr /usr/local/bin/unlimited-ocr-gpu \
  && mkdir -p /workspace /models/huggingface \
  && chmod -R 777 /models

WORKDIR /workspace
ENTRYPOINT ["unlimited-ocr"]
CMD ["--help"]

FROM python:3.12-slim AS cpu

ARG DEBIAN_FRONTEND
ARG UNLIMITED_OCR_REF

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface \
    TRANSFORMERS_CACHE=/models/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /opt
RUN git clone https://github.com/baidu/Unlimited-OCR.git /opt/Unlimited-OCR \
  && cd /opt/Unlimited-OCR \
  && git checkout "${UNLIMITED_OCR_REF}"

RUN python -m pip install --upgrade pip setuptools wheel \
  && python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.10.0 \
    torchvision==0.25.0 \
  && python -m pip install \
    transformers==4.57.1 \
    Pillow==12.1.1 \
    matplotlib==3.10.8 \
    einops==0.8.2 \
    addict==2.4.0 \
    easydict==1.13 \
    pymupdf==1.27.2.2 \
    psutil==7.2.2

COPY scripts/cpu_infer.py /usr/local/bin/unlimited-ocr-cpu
COPY scripts/pdf_raster.py /usr/local/bin/pdf_raster.py
RUN chmod +x /usr/local/bin/unlimited-ocr-cpu \
  && mkdir -p /workspace /models/huggingface \
  && chmod -R 777 /models

WORKDIR /workspace
ENTRYPOINT ["unlimited-ocr-cpu"]
CMD ["--help"]

FROM cpu AS default
