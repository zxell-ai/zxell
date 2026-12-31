# zxell_server

[English](README.md) | 日本語

zxell 分散学習の調整サーバ（FastAPI + PostgreSQL）。
クライアントはタスクを取得し（リース付き）、計算結果を提出する。

## セットアップ

```bash
cd zxell_server
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

設定は環境変数（`ZXELL_` プレフィックス）で渡すのが正式手順。
`ZXELL_DB_URL` と `ZXELL_ADMIN_API_KEY` は必須（未設定だと起動時にエラー）。

```bash
export ZXELL_DB_URL="postgresql://zxell:PASSWORD@localhost/zxell_db"
export ZXELL_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
# 任意: export ZXELL_STORAGE_DIR=~/zxell-storage / export ZXELL_LEASE_SECONDS=3600
```

開発時は `.env.example` を `zxell_server/.env` にコピーして実値を書いてもよい（`.env` は gitignore 済み）。

起動:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

テーブルは起動時に自動作成される（`Base.metadata.create_all`。マイグレーションツールは未導入のため、
既存テーブルへの列追加は手動 ALTER が必要）。

## 認証

- クライアント API: `X-API-Key` ヘッダ。`POST /api/clients/register` で発行されるが、
  **管理者が承認するまで無効**（承認制）。
- 管理 API: `X-Admin-Key` ヘッダ（`ZXELL_ADMIN_API_KEY` と照合）。

## API 一覧

| メソッド/パス | 認証 | 説明 |
|---|---|---|
| `POST /api/clients/register` | なし | 登録申請。API キー発行（status=pending） |
| `GET /api/clients?status=pending` | 管理 | クライアント一覧（承認待ちの確認） |
| `POST /api/clients/{id}/approve` | 管理 | 承認（API キー有効化） |
| `POST /api/clients/{id}/disable` | 管理 | 無効化（却下・強制離脱） |
| `POST /api/tasks` | 管理 | タスク一括投入 |
| `GET /api/tasks/next?types=train&klass=large` | クライアント | リース付きタスク払い出し（types で種別絞り込み。`klass` = large / small でその級向けに計画されたタスクだけを受け取る。省略時は申告 VRAM から判定） |
| `POST /api/results` | クライアント | 結果提出（multipart: task_id / base_weight_version / metrics / artifact / artifact_sha256）。フェーズ 2 の `train` は基準版の照合（ずれていれば 409 でスライスを再キュー）と Δ ファイルの形式検査を行う |
| `POST /api/runs` | 管理 | 分散学習の run を開始（フェーズ 2）: 初期重みを生成してラウンド 1 を開く |
| `GET /api/runs`, `GET /api/runs/{id}` | 管理 | run の要約: 現在のラウンド・基準版・消費トークン・ラウンド別の寄与・eval 結果 |
| `POST /api/runs/{id}/tick` | 管理 | 開いているラウンドを今すぐ締め判定（通常は自動） |
| `POST /api/runs/{id}/stop` | 管理 | run を停止（未処理タスクは cancelled） |
| `POST /api/weights` | 管理 | グローバル重みスナップショット登録 |
| `GET /api/weights/latest` | クライアント | 最新重みのメタデータ |
| `GET /api/weights/{version}` | クライアント | 指定バージョンのメタデータ |
| `GET /api/weights/{version}/download` | クライアント | 重みファイル取得 |
| `GET /api/shards/{name}` | クライアント | トークン化済みシャード取得 |
| `GET /api/status` | 管理 | タスク集計・クライアント一覧・最新重み（ダッシュボード用） |

タスク種別は `preprocess` / `train` / `eval` / `verify`。
`train` の結果提出には `base_weight_version` が必須（ステイルネス対策）。

## フェーズ 2: 同期ラウンド（FedAvg）

分散学習は `rounds.py` が回す。*run* が設定とシャードの割当カーソルを持ち、各*ラウンド*で承認済みクライアント全員に
現在のグローバル重み W_t を基準とする `train` タスクを 1 つずつ配る（`large` = VRAM 6GB 以上はシャード 1 個、
`small` はシャードの 1/16）。全タスクが終わるかラウンドの締切を過ぎると、届いた Δ を処理トークン数で加重平均して
W_{t+1} を新しい重み版として登録し、次のラウンドを開く。`large` のスライスはシャード一覧の前から、`small` は後ろから
（末尾の端数シャードは飛ばす）取る。未完のスライスは後で再発行する。`eval_every_rounds` ラウンドごとに `eval` タスクで
W_t の val 言語別パープレキシティを測る。eval は `train` より優先度を高くしてあり、`large` は先に評価してから学習に入る
（1 台構成で train を優先すると eval が永遠に後回しになるため）。重みの生成・集約・Δ の検査は `zxell_model/weights_cli.py` を
サブプロセスで呼ぶ（モデルの venv が `../zxell_model/.venv` にない場合は `ZXELL_MODEL_PYTHON` で指定）ので、
このサーバに torch は要らない。ラウンドの締めは API 呼び出し（払い出し・結果受領・ステータス）の中で行い、
ロックと run 行の `SELECT ... FOR UPDATE` で直列化している。

クラス別の設定(`large` / `small`): `batch`、`grad_accum`、`dtype`(`bf16` / `fp16` / `fp32`)、`fraction`(small のみ: 1 タスク =
シャードの 1/N)と、`zxell_model/local_train.py` にそのまま渡す小さい GPU 向けの指定 `loss_chunk_tokens`(48k 語彙の logits を
トークン行で分割)、`grad_checkpoint`(各 Block を backward で再計算)、`cpu_optimizer`(fp32 マスター重みと AdamW 状態を CPU に置く)。
下の例の値で S が 2GB の GTX 1050 に載る。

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

1 台でのスモークテストは SQLite（`ZXELL_DB_URL=sqlite:///path/t.db`。トランザクションは `BEGIN IMMEDIATE` で開始）と
`tiny` プリセット、`max_train_shards` / `max_task_tokens` でタスクを小さくして行う。

## curl 例

```bash
ADMIN='X-Admin-Key: <管理キー>'

# クライアント登録（クライアント側）→ 返ってきた api_key を保存
curl -s -X POST localhost:8000/api/clients/register \
  -H 'Content-Type: application/json' \
  -d '{"name": "gpu-box-1", "capabilities": {"gpu": "RTX 3060", "vram_gb": 12}}'

# 承認待ち一覧 → 承認（管理側）
curl -s -H "$ADMIN" 'localhost:8000/api/clients?status=pending'
curl -s -X POST -H "$ADMIN" localhost:8000/api/clients/<client_id>/approve

# タスク投入（管理側）
curl -s -X POST -H "$ADMIN" -H 'Content-Type: application/json' localhost:8000/api/tasks \
  -d '[{"type": "train", "payload": {"shard": "shard_00042.bin", "base_weight_version": 1, "local_steps": 200}}]'

# タスク取得 → 結果提出（クライアント側）
KEY='X-API-Key: <api_key>'
curl -s -H "$KEY" 'localhost:8000/api/tasks/next?types=train'
curl -s -X POST -H "$KEY" localhost:8000/api/results \
  -F task_id=1 -F base_weight_version=1 \
  -F 'metrics={"loss": 2.31, "tokens": 409600}' \
  -F artifact=@delta.bin

# 稼働状況（管理側）
curl -s -H "$ADMIN" localhost:8000/api/status
```
