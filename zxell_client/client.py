"""zxell 分散学習クライアント v2(フェーズ 2)。

サーバに登録 → 管理者の承認を待つ → タスクを取得 → 処理 → 結果を提出、を繰り返す。
v2 では train / eval タスクを本物の処理に置き換えた(v1 はダミー):
  train: 基準重み W_t を GET(キャッシュ)→ zxell_model.local_train で H ステップ学習 → Δ = W' − W_t を POST
  eval : 指定版の重みで val / test の言語別パープレキシティを計算して POST
preprocess / verify は引き続きダミー。

対応 OS: Windows / Linux。依存は requests + zxell_model の依存(torch, numpy)。zxell_model は
リポジトリの兄弟ディレクトリから import する(--model-dir)。

使い方:
    python client.py --shards ~/zxell-shards                     # 常駐ループ(Ctrl+C で終了)
    python client.py --shards ~/zxell-shards --once              # キューが空になったら終了
    python client.py --server http://192.168.1.2 --host-header api.zxell.ai ...   # LAN 内直結
設定は引数または環境変数(ZXELL_SERVER_URL / ZXELL_CLIENT_NAME / ZXELL_CLIENT_TYPES /
ZXELL_STATE_FILE / ZXELL_POLL_SECONDS / ZXELL_API_HOST / ZXELL_SHARDS_DIR / ZXELL_MODEL_DIR /
ZXELL_DEVICE / ZXELL_CLIENT_CLASS)。API キーは初回登録時に発行され、状態ファイル
(既定 ~/.zxell/client.json)に保存される。再登録したい場合はこのファイルを消す。
optimizer の持ち越し状態と重みキャッシュは ~/.zxell/cache/ に置く。
"""

import argparse
import hashlib
import io
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

POLL_SECONDS_DEFAULT = 30
RETRY_MAX = 5  # 通信エラー時のリトライ回数（1 リクエストあたり）
LOG_PREFIX = "[zxell-client]"
CLIENT_VERSION = "v2-fedavg"


def log(msg):
    print("%s %s %s" % (time.strftime("%H:%M:%S"), LOG_PREFIX, msg), flush=True)


# ---------- 設定・状態ファイル ----------


def default_state_file():
    return Path.home() / ".zxell" / "client.json"


def load_state(path):
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return None


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    if os.name == "posix":  # API キーを含むため所有者のみ読み書き可に（Windows は既定 ACL に任せる）
        os.chmod(path, 0o600)


def detect_capabilities(vram_gb_override=None):
    """スペックの自己申告値。サーバ側でクライアント級(large / small)とタスクの大きさの決定に使う。"""
    caps = {
        "os": platform.system(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
        "client_version": CLIENT_VERSION,
    }
    candidates = ["nvidia-smi"]
    if platform.system() == "Windows":
        candidates.append(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
    for exe in candidates:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if out.returncode == 0 and out.stdout.strip():
            fields = [f.strip() for f in out.stdout.strip().splitlines()[0].split(",")]
            caps["gpu"] = fields[0]
            if len(fields) > 1:
                caps["vram"] = fields[1]
                try:
                    caps["vram_gb"] = round(float(fields[1].split()[0]) / 1024, 1)
                except (ValueError, IndexError):
                    pass
            if len(fields) > 2:
                caps["driver"] = fields[2]
            break
    if vram_gb_override is not None:
        caps["vram_gb"] = vram_gb_override
    return caps


# ---------- HTTP（リトライ付き） ----------


class Api:
    def __init__(self, server, api_key=None, host_header=None):
        self.server = server.rstrip("/")
        self.session = requests.Session()
        if api_key:
            self.session.headers["X-API-Key"] = api_key
        if host_header:  # LAN 内で IP 直打ちするときの nginx vhost 振り分け用
            self.session.headers["Host"] = host_header

    def request(self, method, path, **kw):
        """接続エラー・5xx は指数バックオフで再試行する。4xx はそのまま返す
        （呼び出し側が意味を判断する: 403=未承認、404=タスク/重みなし、409=リース喪失・基準版ずれ）。"""
        url = self.server + path
        kw.setdefault("timeout", 600)
        delay = 2
        for attempt in range(1, RETRY_MAX + 1):
            try:
                resp = self.session.request(method, url, **kw)
                if resp.status_code < 500:
                    return resp
                err = "HTTP %d" % resp.status_code
            except requests.RequestException as e:
                err = type(e).__name__
            if attempt == RETRY_MAX:
                raise RuntimeError("%s %s failed after %d attempts (%s)" % (method, path, RETRY_MAX, err))
            log("%s %s -> %s、%d 秒後にリトライ (%d/%d)" % (method, path, err, delay, attempt, RETRY_MAX))
            time.sleep(delay)
            delay = min(delay * 2, 60)
        raise AssertionError("unreachable")

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, **kw):
        return self.request("POST", path, **kw)


# ---------- 登録・承認待ち ----------


def ensure_registered(server, name, state_file, host_header, vram_gb_override):
    state = load_state(state_file)
    if state and state.get("server") == server and state.get("api_key"):
        log("登録済み: client_id=%s (%s)" % (state["client_id"], state_file))
        return state
    api = Api(server, host_header=host_header)
    resp = api.post(
        "/api/clients/register",
        json={"name": name, "capabilities": detect_capabilities(vram_gb_override)},
    )
    resp.raise_for_status()
    body = resp.json()
    state = {"server": server, "client_id": body["client_id"], "api_key": body["api_key"]}
    save_state(state_file, state)
    log("登録申請しました: client_id=%s（管理者の承認待ち）" % body["client_id"])
    return state


# ---------- 学習まわり(zxell_model を遅延 import) ----------


def keep_awake():
    """Windows: このプロセスが生きている間はシステムのスリープ(Modern Standby のアイドルタイムアウト)を抑止する。
    タスクの合間にスリープへ入ると dGPU が落ち、次のタスクが CUDA unknown error で始まらない(再起動が必要)ため。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            log("稼働中はシステムのスリープを抑止します")
    except Exception as e:  # noqa: BLE001 - 抑止できなくても学習はできる
        log("スリープ抑止の設定に失敗しました(続行します): %s" % e)


class GpuError(RuntimeError):
    """GPU(CUDA)側の障害。プロセスの再起動、場合によってはマシンの再起動が必要。"""


class Trainer:
    """重みのキャッシュ・optimizer 状態の持ち越し・zxell_model の呼び出しをまとめる。"""

    def __init__(self, api, model_dir, shards_dir, cache_dir, device):
        sys.path.insert(0, str(model_dir))
        import torch  # noqa: F401  (import 失敗を早めに出す)
        import weights as W
        from config import ModelConfig
        from local_train import run_eval_task, run_local_training
        self.W, self.ModelConfig = W, ModelConfig
        self.run_local_training, self.run_eval_task = run_local_training, run_eval_task
        self.api = api
        self.shards_dir = Path(shards_dir)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        if device == "auto":
            # GPU 前提の既定。CUDA が初期化できないときに黙って CPU へ落ちると、small のスライス 1 個に
            # 数時間かかってラウンドを deadline まで止めてしまうので、明示の --device cpu 以外では終了する
            if not torch.cuda.is_available():
                raise GpuError("CUDA を初期化できません(ドライバがデバイスを見失った可能性)。CPU で学習するなら --device cpu を明示してください")
            device = "cuda"
        self.device = device
        self._client_state = {}

    def gpu_keepalive(self):
        """タスク待ちの間も数十秒おきに GPU に小さな仕事を投げ、アイドルが続かないようにする。
        (GTX 1050 搭載機で、数分のアイドル後の最初の CUDA 呼び出しがデバイス消失で失敗する事象への対策。
        デバイスが既に落ちていればここで CUDA エラーになり、タスクを取る前に終了コード 3 で止まる)"""
        if self.device != "cuda":
            return
        import torch
        torch.empty(1, device="cuda").add_(1)
        torch.cuda.synchronize()

    def weights(self, version):
        """版 version の重み(fp32 dict)を取得。ファイルキャッシュあり。checksum を照合する。"""
        path = self.cache / ("weights_v%06d.pt" % version)
        meta = self.api.get("/api/weights/%d" % version)
        meta.raise_for_status()
        want = meta.json()["checksum_sha256"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != want:
            dl = self.api.get("/api/weights/%d/download" % version)
            dl.raise_for_status()
            if hashlib.sha256(dl.content).hexdigest() != want:
                raise RuntimeError("重み v%d の checksum 不一致" % version)
            path.write_bytes(dl.content)
            # キャッシュは今書いた版 + 直近 1 版だけ残す(更新時刻順。版番号順だと、別サーバやスモークの残骸が
            # 大きい番号で残っているときに今書いた版を消してしまう: 2026-12-31 のスモークで発生)
            others = sorted((q for q in self.cache.glob("weights_v*.pt") if q != path), key=lambda q: q.stat().st_mtime)
            for old in others[:-1]:
                old.unlink(missing_ok=True)
        obj = self.W.load_file(path, expect_kind="weights")
        return obj["tensors"], obj["config"]

    def ensure_shard(self, name):
        p = self.shards_dir / name
        if p.is_file():
            return p
        log("シャード %s が無いので取得します" % name)
        dl = self.api.get("/api/shards/" + name)
        dl.raise_for_status()
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        p.write_bytes(dl.content)
        return p

    def client_state_path(self, run_id):
        return self.cache / ("client_state_run%d.pt" % run_id)

    def load_client_state(self, run_id):
        import torch
        p = self.client_state_path(run_id)
        if run_id in self._client_state:
            return self._client_state[run_id]
        if p.is_file():
            return torch.load(p, map_location="cpu", weights_only=False)
        return None

    def save_client_state(self, run_id, state):
        import torch
        self._client_state[run_id] = state
        torch.save(state, self.client_state_path(run_id))

    def train(self, task):
        p = task["payload"]
        base, cfg_dict = self.weights(p["base_weight_version"])
        if cfg_dict != p["model"]:
            raise RuntimeError("重み v%d の構成がタスクの model と一致しません" % p["base_weight_version"])
        cfg = self.ModelConfig.from_dict(cfg_dict)
        self.ensure_shard(p["shard"])
        started = time.time()
        delta, metrics, new_state = self.run_local_training(
            cfg, base, p, self.shards_dir, self.device, client_state=self.load_client_state(p["run_id"]), log=log)
        self.save_client_state(p["run_id"], new_state)
        data = self.W.pack(delta, cfg_dict, kind="delta")
        metrics.update({"round": p["round"], "client_version": CLIENT_VERSION,
                        "wall_s": round(time.time() - started, 1)})
        return metrics, {"base_weight_version": p["base_weight_version"], "artifact": data,
                         "sha256": hashlib.sha256(data).hexdigest()}

    def eval(self, task):
        p = task["payload"]
        tensors, cfg_dict = self.weights(p["weight_version"])
        cfg = self.ModelConfig.from_dict(cfg_dict)
        split = p.get("split", "val")
        self.ensure_shard("%s_000.bin" % split)
        for extra in ("%s_000.bin.json" % split, "%s_000.langs.u8" % split):
            if not (self.shards_dir / extra).is_file():
                try:
                    self.ensure_shard(extra)
                except Exception:  # noqa: BLE001 - 副ファイルは無くても全体 PPL は出る
                    pass
        metrics = self.run_eval_task(cfg, tensors, p, self.shards_dir, self.device)
        metrics.update({"round": p.get("round"), "client_version": CLIENT_VERSION})
        return metrics, None


# ---------- タスク処理 ----------


def handle_dummy(api, task):
    """preprocess / verify のダミー処理。payload は読むだけで何もしない。"""
    started = time.time()
    time.sleep(1)
    return {"dummy": True, "elapsed_sec": round(time.time() - started, 3)}, None


def submit_result(api, task, metrics, extra):
    data = {"task_id": str(task["id"])}
    files = None
    if metrics is not None:
        data["metrics"] = json.dumps(metrics)
    if extra:
        data["base_weight_version"] = str(extra["base_weight_version"])
        data["artifact_sha256"] = extra["sha256"]
        files = {"artifact": ("delta_task_%d.pt" % task["id"], io.BytesIO(extra["artifact"]))}
    resp = api.post("/api/results", data=data, files=files)
    if resp.status_code == 409:
        # リース喪失・基準版ずれ、または「1 回目の送信はサーバ側で受理済みだが応答だけ失敗し、再送が弾かれた」場合
        log("task %d: 結果は受理されませんでした（%s）" % (task["id"], resp.json().get("detail", "")))
        return False
    resp.raise_for_status()
    return True


def process_one(api, trainer, task):
    log("task %d (%s) を処理します: %s" % (task["id"], task["type"],
        json.dumps({k: v for k, v in task["payload"].items() if k not in ("lr", "model")}, ensure_ascii=False)))
    if task["type"] == "train":
        if trainer is None:
            log("task %d: --shards / --model-dir が無いので train を処理できません" % task["id"])
            return False
        metrics, extra = trainer.train(task)
    elif task["type"] == "eval":
        if trainer is None:
            return False
        metrics, extra = trainer.eval(task)
    else:
        metrics, extra = handle_dummy(api, task)
    if submit_result(api, task, metrics, extra):
        log("task %d: 結果を提出しました %s" % (task["id"], json.dumps(metrics, ensure_ascii=False)))
    return True


# ---------- メインループ ----------


def main():
    env = os.environ.get
    parser = argparse.ArgumentParser(description="zxell client v2")
    parser.add_argument("--server", default=env("ZXELL_SERVER_URL", "https://api.zxell.ai"))
    parser.add_argument("--host-header", default=env("ZXELL_API_HOST", ""), help="IP 直打ち時の Host ヘッダ(例: api.zxell.ai)")
    parser.add_argument("--name", default=env("ZXELL_CLIENT_NAME", socket.gethostname()))
    parser.add_argument("--types", default=env("ZXELL_CLIENT_TYPES", ""),
                        help="希望タスク種別（カンマ区切り。例: train / train,eval。空なら全種別）")
    parser.add_argument("--klass", default=env("ZXELL_CLIENT_CLASS", ""), help="large / small（空ならサーバが VRAM から判定）")
    parser.add_argument("--shards", default=env("ZXELL_SHARDS_DIR", ""), help="シャードのディレクトリ（fetch_shards.py の保存先）")
    parser.add_argument("--model-dir", default=env("ZXELL_MODEL_DIR", str(Path(__file__).resolve().parent.parent / "zxell_model")))
    parser.add_argument("--device", default=env("ZXELL_DEVICE", "auto"))
    parser.add_argument("--vram-gb", type=float, default=None, help="登録時の VRAM 申告を上書き（テスト用）")
    parser.add_argument("--state-file", default=env("ZXELL_STATE_FILE", str(default_state_file())))
    parser.add_argument("--cache-dir", default=env("ZXELL_CACHE_DIR", str(default_state_file().parent / "cache")))
    parser.add_argument("--poll", type=int, default=int(env("ZXELL_POLL_SECONDS", POLL_SECONDS_DEFAULT)),
                        help="タスクが無い/承認待ちのときのポーリング間隔（秒）")
    parser.add_argument("--once", action="store_true", help="キューが空になったら終了する（動作確認用）")
    parser.add_argument("--max-tasks", type=int, default=0, help="N 個処理したら終了（テスト用）")
    args = parser.parse_args()

    state = ensure_registered(args.server, args.name, Path(args.state_file), args.host_header or None, args.vram_gb)
    api = Api(args.server, api_key=state["api_key"], host_header=args.host_header or None)
    trainer = None
    if args.shards:
        keep_awake()
        trainer = Trainer(api, Path(args.model_dir), args.shards, args.cache_dir, args.device)
        log("学習を担当します: device=%s shards=%s" % (trainer.device, args.shards))
    q = []
    if args.types:
        q.append("types=%s" % args.types)
    if args.klass:
        q.append("klass=%s" % args.klass)
    path = "/api/tasks/next" + ("?" + "&".join(q) if q else "")

    approved_seen = False
    done = 0
    while True:
        resp = api.get(path)
        if resp.status_code == 200:
            if not approved_seen:
                log("承認を確認しました。稼働開始します")
                approved_seen = True
            process_one(api, trainer, resp.json())
            done += 1
            if args.max_tasks and done >= args.max_tasks:
                log("%d タスク処理したため終了します（--max-tasks）" % done)
                return 0
            continue  # 連続で次のタスクを取りに行く
        if resp.status_code == 404:  # 承認済みだがタスクなし
            if not approved_seen:
                log("承認を確認しました。稼働開始します")
                approved_seen = True
            if args.once:
                log("キューが空になったため終了します（--once）")
                return 0
            if trainer is not None:
                trainer.gpu_keepalive()
            time.sleep(args.poll)
        elif resp.status_code == 403:  # 未承認（pending / disabled）
            log("承認待ちです（%s）。%d 秒後に再確認します" % (resp.json().get("detail", ""), args.poll))
            time.sleep(args.poll)
        elif resp.status_code == 401:
            log("API キーが無効です。%s を削除して再登録してください" % args.state_file)
            return 1
        else:
            log("想定外の応答: HTTP %d %s" % (resp.status_code, resp.text[:200]))
            time.sleep(args.poll)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        log("終了します")
        sys.exit(0)
    except RuntimeError as e:
        log("エラー: %s" % e)
        if isinstance(e, GpuError) or "CUDA" in str(e) or "cuda" in type(e).__name__.lower():
            log("GPU 側のエラーです(ドライバのリセット、または VRAM 不足)。このプロセスでは続けられないので終了します。"
                "CUDA が復旧していればクライアントの再起動だけで復帰できます(README の自動再起動の例を参照)。"
                "復旧しない場合はマシンの再起動が必要です")
            sys.exit(3)
        log("サーバ側の障害・メンテナンスの可能性があります。時間をおいて再実行してください")
        sys.exit(1)
