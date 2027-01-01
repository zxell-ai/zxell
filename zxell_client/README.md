# zxell_client

English | [日本語](README.ja.md)

Client v2 for zxell distributed training (Windows / Linux).
It loops over: register with the server → wait for administrator approval → fetch a task (with a lease) → process it → submit the result.

Since v2 (phase 2) the `train` and `eval` tasks do real work:

- `train`: download the base weights W_t (cached), train H local steps on the assigned token range of a shard with
  `zxell_model/local_train.py`, and submit Δ = W' − W_t. The AdamW state is kept locally across rounds.
- `eval`: per-language perplexity of a given weight version on val / test.
- `preprocess` / `verify` are still dummies.

`zxell_model` is imported from the sibling directory of this repository (`--model-dir`), so its dependencies
(torch, numpy) must be installed in the client's environment.

## Setup

### Linux (GPU machine)

```bash
cd zxell_client
python3 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install -r requirements.txt numpy sentencepiece
python client.py --shards ~/zxell-shards --server http://192.168.1.2 --host-header api.zxell.ai
```

### Windows (GPU machine)

```bat
cd zxell_client
py -m venv .venv
.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cu126 torch
pip install -r requirements.txt numpy sentencepiece
python client.py --shards C:\zxell-shards --server http://192.168.1.2 --host-header api.zxell.ai
```

The first run sends a registration request and saves the API key to `~/.zxell/client.json`
(`C:\Users\<name>\.zxell\client.json` on Windows).
Until an administrator approves it, the client shows "waiting for approval" and keeps polling; once approved, it starts working automatically.
To register again, delete this file. Shards are read from `--shards` (fetch them first with `zxell_model/fetch_shards.py`;
a missing shard is downloaded on demand).

## Options and environment variables

| Argument | Environment variable | Default | Description |
|---|---|---|---|
| `--server` | `ZXELL_SERVER_URL` | `https://api.zxell.ai` | Server URL |
| `--host-header` | `ZXELL_API_HOST` | (none) | `Host` header when addressing the server by LAN IP (`api.zxell.ai`) |
| `--name` | `ZXELL_CLIENT_NAME` | hostname | Registered name |
| `--types` | `ZXELL_CLIENT_TYPES` | (empty = all types) | Task types to request, e.g. `train,eval` |
| `--klass` | `ZXELL_CLIENT_CLASS` | (server decides from VRAM) | `large` (whole-shard tasks) or `small` (1/16-shard tasks) |
| `--shards` | `ZXELL_SHARDS_DIR` | (none = no training) | Directory with the shards |
| `--model-dir` | `ZXELL_MODEL_DIR` | `../zxell_model` | Where `zxell_model` lives |
| `--device` | `ZXELL_DEVICE` | `auto` | `auto` = CUDA, and exit with an error if CUDA cannot be initialized; pass `cpu` explicitly to train on the CPU |
| `--cache-dir` | `ZXELL_CACHE_DIR` | `~/.zxell/cache` | Weight cache and the carried-over optimizer state |
| `--state-file` | `ZXELL_STATE_FILE` | `~/.zxell/client.json` | Where the API key is stored |
| `--poll` | `ZXELL_POLL_SECONDS` | 30 | Polling interval in seconds when there is no task or approval is pending |
| `--once` / `--max-tasks N` | — | — | Exit when the queue is empty / after N tasks (for testing) |
| `--vram-gb` | — | — | Override the reported VRAM at registration (for testing) |

Network errors and server 5xx responses are retried automatically with exponential backoff (up to 60 seconds × 5 attempts).
A 409 on result submission means the server did not accept it (lease lost, or the base weight version moved on because
the round was already closed); the task's slice is re-issued by the server in a later round.

Exit codes: 0 normal end, 1 server-side trouble, 3 GPU error (CUDA could not be initialized, or a CUDA error such as a
driver reset or out-of-memory during a task). A GPU error cannot be recovered inside the process, so the client exits;
if the driver has recovered, restarting the client is enough, otherwise the machine needs a reboot. For unattended
operation wrap the client in a restart loop, e.g. PowerShell

```powershell
while ($true) { python client.py --server ... --shards ... --klass small --types train; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep -Seconds 60 }
```

or bash `until python client.py ...; do sleep 60; done`. The server treats a vanished client like any other dropout:
its task is cancelled when the round hits its deadline and the slice is re-issued in the next round.

On Windows the client keeps the system from sleeping while it runs (a power request, released when the process exits):
Modern Standby entered on idle timeout between two tasks powers down the discrete GPU, and the next task then fails
with `CUDA error: unknown error` until the machine is rebooted. Keeping the display on is not required.

## Notes for use on the same LAN as the server

`https://api.zxell.ai` goes through an external public route, so machines on the LAN can also
connect to it as is. However, that route limits request bodies to 100MB, and a phase-2 delta of the S model is 116MB,
so training clients on the LAN must connect to the server directly: `--server http://192.168.1.2 --host-header api.zxell.ai`
(nginx on the server speaks HTTP only; TLS is terminated on the public route). Alternatively add
`192.168.1.2 api.zxell.ai` to the hosts file and use `--server http://api.zxell.ai`.

When running on the server machine itself, use `--server http://127.0.0.1:8000`.
