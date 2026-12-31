# Deploy v2 API to Cloud Run

## Intent
Host the v2 flower API and its `/demo` page on Google Cloud Run, deployed
automatically on every push to `main`. Not using Hugging Face. Mirrors the
setup already working in `~/Desktop/pii_redaction_api` (commit `6fc735c`).

## Goals
- Small image: API runtime deps only, CPU-only torch/torchvision.
- Fast, offline cold starts: model weights baked into the image at build time.
- Push to `main` → image built, pushed to Artifact Registry, deployed.

## Non-goals
- GPU inference, autoscaling beyond one instance, custom domain.
- Serving v1 or the training code.
- Switching models without a rebuild (`MODEL_NAME` becomes a build-time choice).

## Anti-goals
- A surprise bill: idle must cost nothing, and spend must have a ceiling.
- Long-lived GCP keys stored in GitHub.

## Approaches
1. **Mirror the PII setup (chosen):** slim Dockerfile + GitHub Actions CD via
   Workload Identity Federation. One-time GCP setup, then hands-off.
2. Slim Dockerfile + manual `gcloud run deploy --source .`. Less setup, but
   deploys depend on remembering to run it.

Chosen: 1. Known path (already done once for PII), and deploys stay automatic.

## Decisions
**Dockerfile**
- `pyproject.toml` gets a `docker` dependency group with only what v2 imports
  at runtime (fastapi[standard], huggingface-hub, safetensors, pillow; torch and
  torchvision installed separately). `uv sync --frozen --only-group docker --no-install-project`.
- Torch + torchvision installed from `https://download.pytorch.org/whl/cpu`,
  pinned to the versions in `uv.lock`.
- Weights for the default model (`convnext_tiny`) downloaded at build time with
  `hf_hub_download`, then `HF_HUB_OFFLINE=1`. `load_model()` is unchanged; it
  finds the weights in the HF cache.
- Run with `uv run --no-sync`. Port stays 8000; Cloud Run is told `--port 8000`.

**GCP** (new project, e.g. `flowers-bengid`, region `us-west1`, same as PII)
- Artifact Registry Docker repo `flowers`.
- `github-deployer` SA (impersonated by GitHub via a WIF pool/provider limited
  to `ben-gid/flowers`) and `api-runtime` SA with no extra roles.
- Repo variables `GCP_PROJECT_ID`, `GCP_WIF_PROVIDER`, `GCP_SERVICE_ACCOUNT`.

**CD** (`.github/workflows/cd.yml`, modeled on PII's)
- On push to `main`, skipping docs/notebooks/markdown-only changes.
- `gcloud run deploy flowers-api --cpu 1 --memory 2Gi --cpu-boost
  --cpu-throttling --min-instances 0 --max-instances 1 --port 8000
  --allow-unauthenticated`. No API key: the demo page must be public.
- Existing `ci.yml` stays as is (its docker build step still verifies the image).

## Left to the builder
- Exact memory: start at 2Gi, drop to 1Gi if a local `docker run` with
  `--memory 1g` serves `/classify` comfortably.
- Exact torch/torchvision pins (read from `uv.lock`).
- The GCP setup commands (run with the user, since they create billable resources).
