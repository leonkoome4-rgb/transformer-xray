# Transformer X-ray

Type a sentence and look inside a language model: how it splits your words into tokens, which words each word pays attention to, and how meaning shifts as the sentence moves up through the layers.

Two containers, one command.

```bash
docker compose up --build
```

Then open **http://localhost:8080**. The first start downloads the model (about 270 MB) into a Docker volume, so give it a minute. After that it starts in seconds.

## What you'll see

| Panel | What it shows |
| --- | --- |
| **Tokens** | The pieces the model actually reads. Long or rare words get split (`##` pieces). |
| **Attention** | For any layer and head: lines and a heatmap showing which tokens each token looks at. Hover a token to trace it. |
| **Meaning map** | Every token's vector squashed to 2D with PCA. Press Play to watch tokens drift as context mixes in, layer by layer. |
| **[MASK] guesses** | Put `[MASK]` in a sentence and see the model's top 5 guesses with probabilities. |

Try the "Who is *it*?" examples. In *"The animal didn't cross the street because it was too tired"*, hover **it** and step through the layers and heads, looking for one that links it to **animal**. Then switch to *"...too wide"* and see whether that head moves to **street**.

## How it fits together

```mermaid
flowchart LR
  B[Browser] -->|:8080| W[web<br/>nginx + static page]
  W -->|/api/* on the internal network| A[api<br/>FastAPI + DistilBERT]
  A --- V[(hf-cache volume<br/>model weights)]
```

- **web** serves the page and forwards `/api/*` to the api. It's the only container with a published port.
- **api** loads the model in a background thread, so it starts answering at once. `/api/health` returns 503 while loading and 200 once ready, and Docker's healthcheck uses that to mark the container healthy.
- **hf-cache** keeps downloaded weights, so rebuilding the image doesn't download the model again.

## Docker concepts in this repo

| Concept | Where |
| --- | --- |
| Image built from a Dockerfile | `api/Dockerfile`, `web/Dockerfile` |
| Layer caching (install dependencies before copying code) | `api/Dockerfile` |
| Smaller image (CPU-only PyTorch) | `api/Dockerfile` |
| Running as a non-root user | `api/Dockerfile` |
| Healthchecks | `api/Dockerfile`, `/api/health` |
| Multi-container app | `docker-compose.yml` |
| Service-to-service networking by name (`http://api:8000`) | `web/nginx.conf` |
| Named volume | `hf-cache` in `docker-compose.yml` |
| Config through environment variables | `.env.example` |
| Dev overrides with live reload | `docker-compose.dev.yml` |
| `.dockerignore` | `api/.dockerignore` |

## Handy commands

```bash
make up      # build and start in the background
make ps      # containers and their health
make logs    # follow logs
make dev     # live reload; API docs at http://localhost:8000/docs
make test    # API tests (no Docker or torch needed)
make down    # stop (keeps the model)
make clean   # stop and delete the model volume
```

## Try another model

Copy `.env.example` to `.env` and change `MODEL_NAME`. Any Hugging Face fill-mask model works, for example `bert-base-uncased`, `distilroberta-base` or `roberta-base`. You can type `[MASK]` whatever the model's own mask token is.

## Run without Docker

```bash
cd api
python -m venv .venv && source .venv/bin/activate
pip install torch && pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open `web/public/index.html` through any static server (for example `python -m http.server 5173 -d web/public`) and add `?api=http://localhost:8000` to the URL.

## API

`POST /api/scan` with `{"text": "..."}` returns:

- `tokens`, `special`: the tokens, and which ones are `[CLS]`/`[SEP]`
- `attention[layer][head][from][to]`
- `embeddings[layer][token] = [x, y]` (layer 0 is before any attention)
- `masks`: top 5 guesses for each `[MASK]`

Full schema at `/docs` when running with `make dev`.

## Tests

```bash
cd api && pip install -r requirements-dev.txt && pytest -q
```

The tests swap the real model for a small fake, so they run in under a second with no download. GitHub Actions runs them, then builds both images, on every push.

## Stack

Python 3.11, FastAPI, Hugging Face Transformers, PyTorch (CPU), NumPy, nginx, vanilla JavaScript, Docker Compose.
