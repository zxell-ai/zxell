# zxell_client

[English](README.md) | 日本語

zxell 分散学習のクライアント v2（Windows / Linux 対応）。
サーバに登録 → 管理者の承認待ち → タスク取得（リース付き）→ 処理 → 結果提出、を繰り返す。

v2（フェーズ 2）から `train` と `eval` は本物の処理になった:

- `train`: 基準重み W_t を取得（キャッシュ）し、割り当てられたシャードのトークン範囲で `zxell_model/local_train.py`
  により H ステップ学習して、Δ = W' − W_t を提出する。AdamW の状態はラウンドをまたいでローカルに保持する。
- `eval`: 指定した重み版の val / test 言語別パープレキシティ。
- `preprocess` / `verify` は引き続きダミー。

`zxell_model` はこのリポジトリの兄弟ディレクトリから import する（`--model-dir`）ので、その依存
（torch, numpy）をクライアントの環境に入れておく。

## セットアップ

### Linux（GPU 機）

```bash
cd zxell_client
python3 -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install -r requirements.txt numpy sentencepiece
python client.py --shards ~/zxell-shards --server http://192.168.1.2 --host-header api.zxell.ai
```

### Windows（GPU 機）

```bat
cd zxell_client
py -m venv .venv
.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cu126 torch
pip install -r requirements.txt numpy sentencepiece
python client.py --shards C:\zxell-shards --server http://192.168.1.2 --host-header api.zxell.ai
```

初回実行で登録申請され、API キーが `~/.zxell/client.json`
（Windows は `C:\Users\<name>\.zxell\client.json`）に保存される。
管理者が承認するまで「承認待ち」を表示してポーリングを続け、承認されると自動で稼働を開始する。
再登録したいときはこのファイルを削除する。シャードは `--shards` から読む（先に `zxell_model/fetch_shards.py` で取得しておく。
無いシャードは必要になった時点でダウンロードする）。

## オプション・環境変数

| 引数 | 環境変数 | 既定値 | 説明 |
|---|---|---|---|
| `--server` | `ZXELL_SERVER_URL` | `https://api.zxell.ai` | サーバ URL |
| `--host-header` | `ZXELL_API_HOST` | （なし） | LAN の IP で直結するときの `Host` ヘッダ（`api.zxell.ai`） |
| `--name` | `ZXELL_CLIENT_NAME` | ホスト名 | 登録名 |
| `--types` | `ZXELL_CLIENT_TYPES` | （空 = 全種別） | 希望タスク種別。例: `train,eval` |
| `--klass` | `ZXELL_CLIENT_CLASS` | （サーバが VRAM から判定） | `large`（シャード 1 個のタスク）/ `small`（1/16 シャードのタスク） |
| `--shards` | `ZXELL_SHARDS_DIR` | （なし = 学習しない） | シャードのディレクトリ |
| `--model-dir` | `ZXELL_MODEL_DIR` | `../zxell_model` | `zxell_model` の場所 |
| `--device` | `ZXELL_DEVICE` | `auto` | `auto` = CUDA を使い、初期化できなければエラー終了。CPU で学習するなら `cpu` を明示 |
| `--cache-dir` | `ZXELL_CACHE_DIR` | `~/.zxell/cache` | 重みキャッシュと持ち越す optimizer 状態 |
| `--state-file` | `ZXELL_STATE_FILE` | `~/.zxell/client.json` | API キーの保存先 |
| `--poll` | `ZXELL_POLL_SECONDS` | 30 | タスク無し/承認待ち時のポーリング間隔（秒） |
| `--once` / `--max-tasks N` | — | — | キューが空になったら終了 / N 個処理したら終了（動作確認用） |
| `--vram-gb` | — | — | 登録時の VRAM 申告を上書き（テスト用） |

通信エラー・サーバ 5xx は指数バックオフ（最大 60 秒 × 5 回）で自動リトライする。
結果提出の 409 は「受理されなかった」（リース喪失、またはラウンドが既に締まって基準版が進んだ）の意味で、
そのタスクのスライスはサーバが後のラウンドで再発行する。

終了コード: 0 正常終了、1 サーバ側の障害、3 GPU エラー（CUDA を初期化できない、またはタスク中のドライバリセット・VRAM 不足などの
CUDA エラー）。GPU エラーはプロセス内では回復できないので終了する。ドライバが復旧していればクライアントの再起動だけで復帰でき、
復旧していなければマシンの再起動が必要。無人運転では再起動ループで包む。PowerShell なら

```powershell
while ($true) { python client.py --server ... --shards ... --klass small --types train; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep -Seconds 60 }
```

bash なら `until python client.py ...; do sleep 60; done`。消えたクライアントはサーバから見れば普通の脱落で、
ラウンドの deadline でタスクが cancelled になり、スライスは次のラウンドで再発行される。

Windows では、クライアントは稼働中システムのスリープを抑止する（電源要求。プロセス終了で解除）。タスクの合間にアイドル
タイムアウトでモダンスタンバイに入ると dGPU が落ち、次のタスクが `CUDA error: unknown error` で始まらず、マシンの再起動が
必要になるため。画面は消えても構わない。

## サーバと同一 LAN 内から使う場合の注意

`https://api.zxell.ai` は外部の公開経路を通しているので、LAN 内のマシンからもそのままつながる。
ただし公開経路にはリクエストボディ上限 100MB があり、フェーズ 2 の S モデルの Δ は 116MB あるため、
LAN 内の学習クライアントはサーバに直結する: `--server http://192.168.1.2 --host-header api.zxell.ai`
（サーバ側の nginx は HTTP のみ。TLS は公開経路側で終端）。hosts ファイルに `192.168.1.2 api.zxell.ai` を
書いて `--server http://api.zxell.ai` でもよい。

サーバマシン自身で動かす場合は `--server http://127.0.0.1:8000` を使う。
