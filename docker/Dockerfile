# Training + inference image. CUDA base for GPU boxes; the code itself runs
# CPU-only too (kernels fall back to eager PyTorch).
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e . 2>/dev/null || true

# quick self-check at build time (CPU): the full unit suite
RUN python -m pytest -q

EXPOSE 8000
# default: serve; override for training, e.g.
#   docker run ... python -m training.pretrain --config training/configs/pretrain_125m.yaml
CMD ["python", "-m", "inference.server.api", \
     "--checkpoint", "checkpoints/125m_dpo/dpo_final.pt", \
     "--tokenizer", "tokenizer/tok32k.json", "--model", "125m", "--port", "8000"]
