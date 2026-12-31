# zxell_server

English | [日本語](README.ja.md)

The coordination server for zxell distributed training (FastAPI + PostgreSQL).
Clients fetch tasks (with a lease) and submit their results.

## Setup

```bash
cd zxell_server
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

The official way to pass settings is through environment variables (`ZXELL_` prefix).
`ZXELL_DB_URL` and `ZXELL_ADMIN_API_KEY` are required (the server fails at startup if either is unset).

```bash
export ZXELL_DB_URL="postgresql://zxell:PASSWORD@localhost/zxell_db"
export ZXELL_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
# Optional: export ZXELL_STORAGE_DIR=~/zxell-storage / export ZXELL_LEASE_SECONDS=3600
```

For development you may instead copy `.env.example` to `zxell_server/.env` and fill in real values (`.env` is gitignored).

Start the server:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Tables are created automatically at startup (`Base.metadata.create_all`. There is no migration tool yet,
so adding a column to an existing table requires a manual ALTER).

## Authentication

- Client API: the `X-API-Key` header. A key is issued by `POST /api/clients/register`, but it is
  **inactive until an administrator approves it** (approval-gated).
- Admin API: the `X-Admin-Key` header (checked against `ZXELL_ADMIN_API_KEY`).

## API reference

| Method / path | Auth | Description |
|---|---|---|
| `POST /api/clients/register` | none | Registration request. Issues an API key (status=pending) |
| `GET /api/clients?status=pending` | admin | List clients (check who is awaiting approval) |
| `POST /api/clients/{id}/approve` | admin | Approve (activates the API key) |
| `POST /api/clients/{id}/disable` | admin | Disable (reject or force out) |
| `POST /api/tasks` | admin | Create tasks in bulk |
| `GET /api/tasks/next?types=train&klass=large` | client | Lease the next task (filter by task type with `types`; `klass` = large / small picks the tasks planned for that client class, default from the client's reported VRAM) |
| `POST /api/results` | client | Submit a result (multipart: task_id / base_weight_version / metrics / artifact / artifact_sha256). For a phase-2 `train` task the server checks the base version (stale → 409 and the slice is re-queued) and the delta file format |
| `POST /api/runs` | admin | Start a distributed training run (phase 2): generates the initial weights, opens round 1 |
| `GET /api/runs`, `GET /api/runs/{id}` | admin | Run summary: current round, base version, tokens done, per-round contributions, eval results |
| `POST /api/runs/{id}/tick` | admin | Close the open round now if it is complete or past its deadline (normally automatic) |
| `POST /api/runs/{id}/stop` | admin | Stop a run (cancels its pending tasks) |
| `POST /api/weights` | admin | Register a global weight snapshot |
| `GET /api/weights/latest` | client | Metadata of the latest weights |
| `GET /api/weights/{version}` | client | Metadata of a given version |
| `GET /api/weights/{version}/download` | client | Download the weight file |
| `GET /api/shards/{name}` | client | Download a tokenized shard |
| `GET /api/status` | admin | Task counts, client list, and latest weights (for the dashboard) |

Task types are `preprocess` / `train` / `eval` / `verify`.
Submitting a `train` result requires `base_weight_version` (to handle staleness).

## Phase 2: synchronous rounds (FedAvg)

`rounds.py` runs the distributed training: a *run* holds the configuration and a shard cursor, each *round* hands
every approved client one `train` task against the current global weights W_t (a `large` client — 6 GB VRAM or more —
gets a whole shard, a `small` client gets 1/16 of a shard), and when all tasks are done or the round's deadline passes
the server averages the submitted deltas weighted by tokens processed, registers W_{t+1} as a new weight version and
opens the next round. `large` slices are taken from the front of the shard list, `small` slices from the back (skipping a
short tail shard). Unfinished slices are re-issued later; every `eval_every_rounds` rounds an `eval` task measures
per-language perplexity of W_t on val — it is issued with a higher priority than `train`, so the `large` client evaluates
first and then trains (with a single client, a lower priority would starve the eval forever). Weight generation, aggregation and delta checks run in a subprocess of
`zxell_model/weights_cli.py` (set `ZXELL_MODEL_PYTHON` if the model venv is not at `../zxell_model/.venv`), so this
server needs no torch. Round closing happens inside the API calls themselves (task lease, result submission, status),
serialized with a lock and `SELECT ... FOR UPDATE` on the run row.

Per-class options (`large` / `small`): `batch`, `grad_accum`, `dtype` (`bf16` / `fp16` / `fp32`), `fraction` (small only: 1/N of a
shard per task), and the small-GPU knobs passed through to `zxell_model/local_train.py`: `loss_chunk_tokens` (chunk the
48k-vocab logits by token rows), `grad_checkpoint` (recompute each block in backward) and `cpu_optimizer` (fp32 master
weights and AdamW state on the CPU). The S preset fits a 2 GB GTX 1050 with the values in the example below.

```bash
curl -s -X POST -H "$ADMIN" -H 'Content-Type: application/json' localhost:8000/api/runs -d '{
  "name": "S_fedavg", "preset": "S", "total_tokens": 2949120000,
  "lr": {"peak": 6e-4, "min_ratio": 0.1, "warmup_tokens": 16384000},
  "large": {"batch": 32, "grad_accum": 1, "dtype": "bf16"},
  "small": {"batch": 4, "grad_accum": 8, "dtype": "fp32", "fraction": 16,
            "loss_chunk_tokens": 512, "grad_checkpoint": true, "cpu_optimizer": true},
  "eval_every_rounds": 5, "eval_max_tokens": 1000000, "deadline_seconds": 3600}'
curl -s -H "$ADMIN" localhost:8000/api/runs/1
```

A smoke test on one machine uses SQLite (`ZXELL_DB_URL=sqlite:///path/t.db`, transactions are started with
`BEGIN IMMEDIATE`) with a `tiny` preset and `max_train_shards` / `max_task_tokens` to keep tasks small.

## curl examples

```bash
ADMIN='X-Admin-Key: <admin key>'

# Register a client (client side) -> save the returned api_key
curl -s -X POST localhost:8000/api/clients/register \
  -H 'Content-Type: application/json' \
  -d '{"name": "gpu-box-1", "capabilities": {"gpu": "RTX 3060", "vram_gb": 12}}'

# List pending clients -> approve (admin side)
curl -s -H "$ADMIN" 'localhost:8000/api/clients?status=pending'
curl -s -X POST -H "$ADMIN" localhost:8000/api/clients/<client_id>/approve

# Create tasks (admin side)
curl -s -X POST -H "$ADMIN" -H 'Content-Type: application/json' localhost:8000/api/tasks \
  -d '[{"type": "train", "payload": {"shard": "shard_00042.bin", "base_weight_version": 1, "local_steps": 200}}]'

# Fetch a task -> submit a result (client side)
KEY='X-API-Key: <api_key>'
curl -s -H "$KEY" 'localhost:8000/api/tasks/next?types=train'
curl -s -X POST -H "$KEY" localhost:8000/api/results \
  -F task_id=1 -F base_weight_version=1 \
  -F 'metrics={"loss": 2.31, "tokens": 409600}' \
  -F artifact=@delta.bin

# Status (admin side)
curl -s -H "$ADMIN" localhost:8000/api/status
```
