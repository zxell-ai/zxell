# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

zxell is a distributed AI training project: a multilingual news-article corpus (~8M articles / ~6.5B tokens in English/German/French/Japanese) is used to train a from-scratch GPT-style language model, with computation distributed across low-spec client machines instead of high-end GPUs. This monorepo contains:

- `zxell_server/` — the coordination server (FastAPI). Clients register, lease tasks, and post results; the server also versions/distributes model weights and training shards.
- `zxell_client/` — client v2 (Windows/Linux). Register → wait for approval → lease task → process → post result. `train` runs real local training via `zxell_model/local_train.py` and posts a weight delta; `eval` measures per-language perplexity; `preprocess`/`verify` are still dummies.
- `zxell_prep/` — phase-1 data preparation scripts (see below).
- `website/` — static landing pages for https://zxell.ai (`index.html` English, `ja/index.html` Japanese), deployed by copying to `/var/www/zxell.ai/`.

Project planning documents (in Japanese) live in `_private/` (untracked): `_private/reviews/` is the running review correspondence, `_private/reports/roadmap.md` is the canonical roadmap and decision log.

## Running the Server

The server lives in `zxell_server/` and uses flat imports (`import models, schemas`), so it must be run from inside that directory:

```bash
cd zxell_server
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export ZXELL_DB_URL="postgresql://user:password@localhost/zxell_db"  # required, no default
export ZXELL_ADMIN_API_KEY="..."                                     # required, no default
.venv/bin/uvicorn main:app --reload
```

Settings are defined in `config.py` (pydantic-settings, `ZXELL_` prefix, optional `.env` file — see `.env.example`). Other settings: `ZXELL_STORAGE_DIR` (shards/weights/artifacts directory, default `storage`), `ZXELL_LEASE_SECONDS` (task lease, default 3600). Passing them as environment variables is the official procedure; never put real credentials in `config.py`. `ZXELL_DB_URL` must point at PostgreSQL; startup fails with a pydantic ValidationError if a required setting is unset. Tables are auto-created on startup via `models.Base.metadata.create_all` (no migrations tooling).

Production runs on the home server as systemd unit `zxell-server` (uvicorn on 127.0.0.1:8000, `EnvironmentFile=/etc/zxell/env`, `ZXELL_STORAGE_DIR` = `~/zxell-storage` of the service user, on the internal disk), behind nginx (plain HTTP on port 80, `client_max_body_size 512m`). Public HTTPS for `https://zxell.ai` and `https://api.zxell.ai` is provided by an external TLS-terminating front that forwards to nginx :80 (no origin certificate). That front caps request bodies at 100MB, so LAN machines that need larger uploads talk to nginx directly over plain HTTP (see `zxell_client/README.md`). Do not name the hosting/front-end provider or other infrastructure specifics in public files (code, READMEs, devlog); likewise keep the corpus source's table names, the dump file name, and backup-disk paths out of READMEs and docs. `requirements.txt` is pinned for the production Python (currently 3.14).

There are currently no tests or lint configuration.

## Architecture

Single FastAPI app (`zxell_server/main.py`) over six tables (`models.py`):

- `clients` — approval-gated workers (`pending` → `approved` / `disabled`), per-client `api_key`, `capabilities` JSON, `trust_score`.
- `tasks` — leased work queue: `type` (`preprocess` / `train` / `eval` / `verify`), JSON `payload`, `status` (`pending` → `leased` → `done`/`failed`), lease expiry with automatic re-queue and `max_attempts`.
- `results` — posted results: `metrics` JSON, optional uploaded artifact (stored under `ZXELL_STORAGE_DIR`, path in `artifact_path`), and for `train` results a required `base_weight_version` (staleness handling).
- `weight_versions` — versioned global weights with checksum, uploaded/downloaded via the API.

Auth (`auth.py`): every client API requires the `X-API-Key` header of an approved client (401/403 otherwise); admin APIs (client approval, task creation, weight upload, `/api/status`) require `X-Admin-Key`. `/dashboard` serves a static admin dashboard (`dashboard.html`) that calls `/api/status` with the admin key.

- `runs` / `rounds` — phase-2 distributed training (`rounds.py`): a run holds the config and shard cursors; each synchronous round issues one `train` task per approved client (`large` = whole shard, `small` = 1/16 shard, chosen by reported VRAM), closes when all tasks are done or the deadline passes, aggregates the deltas by FedAvg weighted by tokens, registers the new weight version and opens the next round. Closing is triggered from the API calls themselves (`tick()`), serialized with a process lock plus `FOR UPDATE` on the run row, and commits while holding the lock. Weight init / aggregation / delta checks shell out to `zxell_model/weights_cli.py` (`ZXELL_MODEL_PYTHON`, default `../zxell_model/.venv/bin/python`) because both directories have a `config.py` and the server venv has no torch. Transfer format is fp32 (`zxell_model/weights.py`, `lm_head` omitted); compression is a phase-3 topic. Per-class config may carry small-GPU knobs that the server passes through to `local_train.py`: `loss_chunk_tokens`, `grad_checkpoint`, `cpu_optimizer` (the S preset fits the 2 GB GTX 1050 with batch 4 x accum 8, fp32, all three on; `zxell_model/memcheck.py` measures this).

Key endpoints: `POST /api/clients/register`, `GET /api/clients`, `POST /api/clients/{id}/approve`, `POST /api/clients/{id}/disable`, `POST /api/tasks`, `GET /api/tasks/next?types=&klass=` (leases one task, `FOR UPDATE SKIP LOCKED`), `POST /api/results` (with `artifact_sha256`; phase-2 train results are checked for base version and delta format, stale → 409 and the slice is re-queued), `POST /api/weights` / `GET /api/weights/latest|{version}|{version}/download`, `GET /api/shards/{name}`, `POST /api/runs`, `GET /api/runs[/{id}]`, `POST /api/runs/{id}/tick|stop`, `GET /api/status`.

Smoke-testing the server on one machine: `ZXELL_DB_URL=sqlite:///…` (SQLite transactions are started with `BEGIN IMMEDIATE`; production is PostgreSQL), a temp `ZXELL_STORAGE_DIR` with a few shards symlinked, a run with `preset tiny`, `max_train_shards`, `max_task_tokens`, and two `zxell_client/client.py` processes with `--klass large/small --device cpu --vram-gb`. Never run `pkill -f` with a pattern that also matches the command line you are running it from (the whole chain gets killed, exit 144); stop and start in separate commands.

## Data preparation (`zxell_prep/`)

The corpus source of truth is the 2025-03-30 MySQL backup dump (`.sql.gz`; the live MySQL was lost with the old server's disk in 2026-09). Pipeline order:

1. `parse_dump.py <dump.sql.gz> <outdir>` — stream-parse the dump into a verified JSONL snapshot (re-reads what it wrote; fails on any corruption).
2. `extract_sample.py <outdir> [snapshot_dir]` — sample corpus for tokenizer work (reads the snapshot).
3. `train_compare_tokenizers.py <workdir> build|train48|train64|report` — SentencePiece BPE training and 48k-vs-64k comparison (48k adopted).
4. `compute_boundaries.py <workdir> [snapshot_dir]` — per-language train/val/test boundaries (newest 8,000 articles per language to test, the 3,000 before them to val) → `boundaries.json`.
5. `tokenize_full.py <workdir> encode|shard|all [limit]` — full tokenization and sharding; paths overridable via `ZXELL_SNAPSHOT`, `ZXELL_SP_MODEL`, `ZXELL_SHARDS_DIR`; requires `boundaries.json` in the workdir.

`textprep.py` holds the text cleanup shared by steps 2 and 5; `peek_shard.py` decodes a shard for eyeballing. Each `zxell_*` directory has an English `README.md` and a Japanese `README.ja.md` — keep the two in sync when editing either.

Data locations on the server: snapshot `~/zxell-archive/snapshot_20260905`, tokenizer/intermediates `~/zxell-work/`, shards `~/zxell-storage/shards` (these are the script defaults). The original dump lives in `~/zxell-archive/` with a second copy on a separate backup disk; exact paths and file names are in the layout reports under `_private/reports/`.

All long steps verify their own output (write-then-re-read hashing) — keep that pattern for new steps; it has caught real silent corruption before.

## Conventions

- Commits are authored as `zxell-ai <214323922+zxell-ai@users.noreply.github.com>` (repo-local git config).
- Never commit real credentials, `_private/`, model weights, shards, or DB dumps. Only code and the website are public (GPL-3.0).
- The devlog (https://zxell.ai/devlog/) is generated by `website/tools/build_devlog.py` from owner-approved edited copies in `_private/publish/` (originals in `_private/reviews/` are never modified). Both `website/devlog/` and `website/tools/` are gitignored: the only copy of the devlog is the deployed one (`build_devlog.py --deploy` rsyncs to `/var/www/zxell.ai/devlog/`; linked from the top pages since 2026-10-02; `--noindex` exists only for pre-release checks). Never hand-edit the generated HTML. Edits only delete (marked `[[省略: …]]`) or replace paths/hosts with role names; the build refuses to write if it finds leak patterns or terms from `_private/publish/blocklist.txt`.
- Per-phase summary reports (https://zxell.ai/reports/, English; `/reports/ja/`, Japanese) work the same way: `website/tools/build_reports.py [--deploy] [--noindex]` renders the edited copies in `_private/publish/reports/{en,ja}/` (same file name = same document in both languages; keep them in sync) with the devlog's renderer and leak check, and `website/reports/` is gitignored too. Never name the outlets the corpus was collected from, in public or in new internal notes; table and column names are fine.
