# Use a slim Python image matching project requirements
FROM python:3.13-slim

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Sync API runtime deps only - no torch yet
RUN uv sync --frozen --only-group docker --no-install-project --no-cache

# CPU torch: Cloud Run has no GPU, and the CUDA wheels are several GB.
# Versions match uv.lock.
RUN uv pip install torch==2.13.0 torchvision==0.28.0 \
    --index-url https://download.pytorch.org/whl/cpu \
    --reinstall --no-cache

# Bake the weights in: downloading at startup slows every cold start, and
# Cloud Run's filesystem is RAM, so it would also eat into the memory limit.
# Must match MODEL_REGISTRY["convnext_tiny"] in api/app/v2/utils/helpers.py.
RUN uv run --no-sync python -c "from huggingface_hub import hf_hub_download; hf_hub_download('bengid/convnext-tiny-flower-classifier', 'convnext-tiny-flower-classifier.safetensors')"
ENV HF_HUB_OFFLINE=1

# Copy v2 of the application
COPY api/app/v2 /flowers/api/app/v2
COPY src/ /flowers/src/
# for class labels
COPY data/Oxford-102_Flower_dataset_labels.txt /flowers/data/

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/flowers/
ENV DATA_ROOT=/flowers/data/

# Run the application
EXPOSE 8000
# --no-sync so uv doesn't install the full project dependencies
CMD ["uv", "run", "--no-sync", "python", "-m", "api.app.v2.main"]
