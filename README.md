# Kepler Q-Max QNN Backend

FastAPI inference service for the trained 25-qubit, 9-layer QNN model.

## Endpoints
- `GET  /` — service info
- `GET  /health` — health check
- `POST /predict` — run inference (body: `{ "input": [...], "backend": "pennylane" }`)
- `POST /compare` — run all 3 backends
- `GET  /circuit` — circuit diagram

## Auth
Set `API_KEY` env var. Clients send either:
- `Authorization: Bearer <key>`, or
- `X-API-Key: <key>`

If `API_KEY` is empty, auth is disabled.

## Deploy on Render
1. Push this folder to a GitHub repo (e.g. `kepler-qnn-backend`).
2. On Render → **New → Web Service** → connect repo.
3. Render auto-detects `Dockerfile` and `render.yaml`.
4. Add env var `API_KEY` (any random string, e.g. generate with `openssl rand -hex 16`).
5. Deploy. First build takes ~5–10 min (torch + qiskit).

## Local test
```bash
pip install -r requirements.txt
uvicorn main:app --reload
curl -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"input":[0.1,0.2,0.3], "backend":"pennylane"}'
```
