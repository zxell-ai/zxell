"""分散学習ラウンドの管理(フェーズ 2、review27 3〜4 章)。

run(学習の実行単位)→ round(同期ラウンド)→ task(クライアント 1 台分の局所学習)の 3 層。
- create_run: 設定を受け取り、初期重み(ラウンド 0 の W_0)をサーバで生成して登録し、最初のラウンドを開く
- open_round: 承認済みクライアントの構成(large / small)に合わせて train タスクを発行する。
  large(VRAM 6GB 以上)= シャード 1 個、small = シャードの 1/16(トークン範囲)。未処理に戻った
  スライス(pending_slices)があれば先に再発行する。eval_every_rounds ごとに eval タスクも出す
- tick: 開いているラウンドが「全タスク完了」か「締切」に達していれば close_round する
- close_round: 検証済みの Δ をトークン数で加重平均 → 新しい重み版を登録 → 次のラウンドを開く。
  未完了タスクは cancelled にし、そのスライスを pending_slices に戻す(次ラウンドで新しい基準版の下でやり直す)

重みの実体は storage の weights/ に fp32 で置く(zxell_model/weights.py の形式)。集約は CPU で足りる
(S で 29M パラメータの加重和は 1 秒未満)。
"""

import json
import os
import statistics
import subprocess
import threading
from datetime import timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

import models
import storage
from config import settings
from models import utcnow

LARGE_MIN_VRAM_GB = 6
DEFAULT_SMALL_FRACTION = 16
OUTLIER_FACTOR = 5.0  # |Δ| がラウンド中央値の 5 倍を超えたら隔離

# 重みの生成・集約・検査は zxell_model/weights_cli.py を別プロセスで呼ぶ(config.py の名前衝突回避と、
# サーバ環境に torch を入れないため)。実行する python は環境変数で差し替えられる。
MODEL_DIR = Path(__file__).resolve().parent.parent / "zxell_model"
MODEL_PYTHON = os.environ.get("ZXELL_MODEL_PYTHON", str(MODEL_DIR / ".venv" / "bin" / "python"))


def model_cli(*args):
    proc = subprocess.run([MODEL_PYTHON, str(MODEL_DIR / "weights_cli.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=str(MODEL_DIR), timeout=600)
    if proc.returncode != 0:
        raise RuntimeError("weights_cli %s failed: %s" % (args[0], (proc.stderr or proc.stdout)[-500:]))
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ---------- クライアント分類 ----------


def vram_gb(client):
    caps = client.capabilities or {}
    if "vram_gb" in caps:
        try:
            return float(caps["vram_gb"])
        except (TypeError, ValueError):
            return 0.0
    v = str(caps.get("vram", "")).lower().replace(",", "")   # 例: "2048 MiB" / "12288 MiB"
    try:
        num = float(v.split()[0])
    except (IndexError, ValueError):
        return 0.0
    return num / 1024 if "mib" in v or "mb" in v else num


def client_class(client):
    return "large" if vram_gb(client) >= LARGE_MIN_VRAM_GB else "small"


# ---------- 重みファイル ----------


def _next_version_path(db):
    latest = db.execute(select(models.WeightVersion.version).order_by(models.WeightVersion.version.desc()).limit(1)).scalar()
    version = (latest or 0) + 1
    return version, storage.weights_dir() / ("v%06d.pt" % version)


def _register_version(db, version, dest, digest, note):
    wv = models.WeightVersion(version=version, filename=dest.name, checksum_sha256=digest,
                              size_bytes=dest.stat().st_size, note=json.dumps(note))
    db.add(wv)
    db.flush()
    return wv


def _version_path(db, version):
    wv = db.get(models.WeightVersion, version)
    return storage.weights_dir() / wv.filename


# ---------- run ----------


def _shards_index():
    p = storage.shards_dir() / "shards_index.json"
    idx = json.loads(p.read_text())
    return [(s["name"], int(s["tokens"])) for s in idx["shards"] if s["split"] == "train"]


def _small_start(shards):
    """small が後ろから食べ始めるシャードの添字。末尾の端数シャード(例: train_111 は 1.3M トークンで、
    1/16 スライスが 2 ステップ分しかない)は飛ばし、最大サイズの 9 割以上あるシャードから始める。"""
    full = max(n for _, n in shards) * 0.9
    for i in range(len(shards) - 1, -1, -1):
        if shards[i][1] >= full:
            return i
    return len(shards) - 1


def create_run(db: Session, cfg: dict) -> models.Run:
    """cfg: name, preset, total_tokens, lr{peak,min_ratio,warmup_tokens}, large{batch,grad_accum,dtype},
    small{batch,grad_accum,dtype,fraction}, seed, eval_every_rounds, eval_max_tokens, deadline_seconds,
    max_train_shards(スモーク用)。"""
    preset = cfg.get("preset", "S")
    model_dict = model_cli("preset-config", "--preset", preset, "--model", json.dumps(cfg.get("model", {})))["model"]
    shards = _shards_index()
    if cfg.get("max_train_shards"):
        shards = shards[: int(cfg["max_train_shards"])]
    if not shards:
        raise ValueError("no train shards in shards_index.json")
    config = {
        "preset": preset, "model": model_dict, "seed": int(cfg.get("seed", 20260929)),
        "total_tokens": int(cfg["total_tokens"]),
        "lr": {"peak": float(cfg["lr"].get("peak", 6e-4)), "min_ratio": float(cfg["lr"].get("min_ratio", 0.1)),
               "warmup_tokens": int(cfg["lr"].get("warmup_tokens", 500 * 32 * 1024)),
               "total_tokens": int(cfg["total_tokens"])},
        "large": {"batch": 32, "grad_accum": 1, "dtype": "bf16", **cfg.get("large", {})},
        "small": {"batch": 8, "grad_accum": 4, "dtype": "fp16", "fraction": DEFAULT_SMALL_FRACTION, **cfg.get("small", {})},
        "ctx": int(cfg.get("ctx") or model_dict["ctx"]),
        "eval_every_rounds": int(cfg.get("eval_every_rounds", 5)),
        "eval_max_tokens": int(cfg.get("eval_max_tokens", 1_000_000)),
        "deadline_seconds": int(cfg.get("deadline_seconds") or settings.lease_seconds),
        "max_task_tokens": int(cfg.get("max_task_tokens", 0)),
        "shards": shards,                 # [(name, tokens)]
        "large_cursor": 0,                # 次に large に配るシャードの添字(前から)
        "small_cursor": [_small_start(shards), 0],  # [シャード添字(後ろから), スライス番号]
        "pending_slices": [],             # やり直し待ち [{"class","shard","tok_start","tok_end"}]
    }
    run = models.Run(name=cfg.get("name", "run"), config=config, status="running", current_round=0, tokens_done=0)
    db.add(run)
    db.flush()
    version, dest = _next_version_path(db)
    info = model_cli("init", "--preset", preset, "--model", json.dumps(cfg.get("model", {})),
                     "--seed", config["seed"], "--out", dest)
    wv = _register_version(db, version, dest, info["sha256"], {"run_id": run.id, "round": 0, "global_tokens": 0})
    run.base_version = wv.version
    db.flush()
    open_round(db, run)
    db.commit()
    return run


# ---------- round ----------


def _take_slice(config, klass):
    """次に配るスライスを決める(pending があればそれを優先)。無ければ None。"""
    for i, s in enumerate(config["pending_slices"]):
        if s["class"] == klass:
            return config["pending_slices"].pop(i)
    shards = config["shards"]
    if klass == "large":
        i = config["large_cursor"]
        if i >= len(shards) or i > config["small_cursor"][0]:
            return None
        config["large_cursor"] = i + 1
        name, n = shards[i]
        return {"class": "large", "shard": name, "tok_start": 0, "tok_end": n}
    si, k = config["small_cursor"]
    if si < config["large_cursor"] or si < 0:
        return None
    name, n = shards[si]
    frac = int(config["small"]["fraction"])
    piece = n // frac
    s = {"class": "small", "shard": name, "tok_start": k * piece, "tok_end": (k + 1) * piece if k < frac - 1 else n}
    k += 1
    if k >= frac:
        si, k = si - 1, 0
    config["small_cursor"] = [si, k]
    return s


def _task_payload(run, rnd, sl):
    c = run.config
    klass = c[sl["class"]]
    if c.get("max_task_tokens"):  # スモーク用: タスクを小さく切る(残りは捨てる)
        sl["tok_end"] = min(sl["tok_end"], sl["tok_start"] + int(c["max_task_tokens"]))
    tokens = sl["tok_end"] - sl["tok_start"]
    per_step = klass["batch"] * klass["grad_accum"] * c["ctx"]
    steps = max(1, tokens // per_step)
    return {
        "run_id": run.id, "round": rnd.number, "base_weight_version": rnd.base_version,
        "client_class": sl["class"], "shard": sl["shard"], "tok_start": sl["tok_start"], "tok_end": sl["tok_end"],
        "steps": steps, "batch": klass["batch"], "grad_accum": klass["grad_accum"], "ctx": c["ctx"],
        "dtype": klass["dtype"], "seed": c["seed"] * 1000 + rnd.number * 10 + (0 if sl["class"] == "large" else 1),
        "lr": {**c["lr"], "global_tokens_at_start": int(run.tokens_done)},
        "model": c["model"], "wd": 0.1, "clip": 1.0,
        **({"loss_chunk_tokens": int(klass["loss_chunk_tokens"])} if klass.get("loss_chunk_tokens") else {}),
        **({"grad_checkpoint": True} if klass.get("grad_checkpoint") else {}),
        **({"cpu_optimizer": True} if klass.get("cpu_optimizer") else {}),
    }


def open_round(db: Session, run: models.Run):
    number = run.current_round + 1
    rnd = models.Round(run_id=run.id, number=number, base_version=run.base_version, status="open",
                       deadline_at=utcnow() + timedelta(seconds=run.config["deadline_seconds"]))
    db.add(rnd)
    db.flush()
    clients = db.execute(select(models.Client).where(models.Client.status == "approved")).scalars().all()
    config = dict(run.config)
    planned = []
    for cl in clients:
        sl = _take_slice(config, client_class(cl))
        if sl is None:
            continue
        task = models.Task(type="train", payload=_task_payload(run, rnd, sl), priority=10, max_attempts=3)
        db.add(task)
        planned.append(sl)
    if number % config["eval_every_rounds"] == 0:
        # train より高い優先度: large はラウンド冒頭で基準版 W_{t} を評価してから局所学習に入る。
        # (train を優先すると、1 台構成では結果提出 → 即締め → 次の train 発行が続いて eval が永遠に後回しになる)
        db.add(models.Task(type="eval", priority=20, payload={
            "run_id": run.id, "round": number, "weight_version": run.base_version, "client_class": "large",
            "split": "val", "max_tokens": config["eval_max_tokens"], "model": config["model"], "dtype": "bf16"}))
    run.config = config       # cursor の更新を書き戻す(JSON 列は再代入で変更検知)
    run.current_round = number
    rnd.info = {"planned": planned, "n_clients": len(clients)}
    db.flush()
    return rnd


def _round_tasks(db, run, rnd):
    stmt = select(models.Task).where(models.Task.type == "train",
                                     models.Task.payload["run_id"].as_integer() == run.id,
                                     models.Task.payload["round"].as_integer() == rnd.number)
    return db.execute(stmt).scalars().all()


_TICK_LOCK = threading.Lock()


def tick(db: Session):
    """開いているラウンドを必要に応じて締める。API の払い出し・結果受領・ステータスから呼ぶ。

    複数のリクエストが同時に締めようとすると版番号が衝突する(2026-12-27 のスモークで再現: 2 台の結果が
    同時に届き UNIQUE constraint failed)。プロセス内はロックで、プロセス間は Run 行の FOR UPDATE で直列化する。"""
    with _TICK_LOCK:
        runs = db.execute(select(models.Run).where(models.Run.status == "running").with_for_update()).scalars().all()
        for run in runs:
            rnd = db.execute(select(models.Round).where(models.Round.run_id == run.id, models.Round.status == "open")
                             .with_for_update()).scalars().first()
            if rnd is None:
                open_round(db, run)
                continue
            tasks = _round_tasks(db, run, rnd)
            all_done = bool(tasks) and all(t.status in ("done", "failed", "cancelled") for t in tasks)
            deadline = rnd.deadline_at
            if deadline.tzinfo is None:  # SQLite は timezone 付き列でも naive で返す(スモーク用)
                deadline = deadline.replace(tzinfo=timezone.utc)
            if all_done or utcnow() >= deadline:
                close_round(db, run, rnd)
        # ロックを持ったままコミットする。先にロックを離すと、別リクエストが未コミットの「まだ open」の
        # ラウンドを見て二重に締め、版番号が衝突する(2026-12-27 の 2 回目のスモークで再現)
        db.commit()


def close_round(db: Session, run: models.Run, rnd: models.Round):
    db.refresh(rnd)
    if rnd.status != "open":  # 直前に別のリクエストが締めていた
        return
    tasks = _round_tasks(db, run, rnd)
    task_ids = [t.id for t in tasks]
    results = db.execute(select(models.Result).where(models.Result.task_id.in_(task_ids) if task_ids else False,
                                                     models.Result.status == "verified")).scalars().all() if task_ids else []
    # 外れ値の隔離(|Δ| がラウンド中央値の OUTLIER_FACTOR 倍超)
    norms = [float((r.metrics or {}).get("delta_norm", 0.0)) for r in results]
    accepted, rejected = [], []
    if len(norms) >= 3:
        med = statistics.median(norms)
        for r, n in zip(results, norms):
            (rejected if med > 0 and n > OUTLIER_FACTOR * med else accepted).append(r)
    else:
        accepted = list(results)
    for r in rejected:
        r.status = "rejected"
    config = dict(run.config)
    # 未完・却下のスライスは戻す(次ラウンドで新しい基準版の下でやり直す)
    accepted_task_ids = {r.task_id for r in accepted}
    for t in tasks:
        if t.id in accepted_task_ids:
            continue
        p = t.payload
        config["pending_slices"].append({"class": p["client_class"], "shard": p["shard"],
                                         "tok_start": p["tok_start"], "tok_end": p["tok_end"]})
        if t.status in ("pending", "processing"):
            t.status = "cancelled"
            t.lease_expires_at = None
    contributions = {}
    if accepted:
        specs, tokens = [], 0
        for r in accepted:
            n = max(int((r.metrics or {}).get("tokens", 0)), 1)
            specs += ["--delta", "%s:%d" % (Path(settings.storage_dir) / r.artifact_path, n)]
            tokens += n
            contributions[r.client_id] = contributions.get(r.client_id, 0) + n
        version, dest = _next_version_path(db)
        info = model_cli("aggregate", "--base", _version_path(db, rnd.base_version), "--out", dest, *specs)
        wv = _register_version(db, version, dest, info["sha256"], {"run_id": run.id, "round": rnd.number,
                                                                    "global_tokens": int(run.tokens_done) + tokens, "n_results": len(accepted)})
        run.tokens_done = int(run.tokens_done) + tokens
        run.base_version = wv.version
        rnd.result_version = wv.version
        rnd.tokens = tokens
        rnd.n_results = len(accepted)
    rnd.status = "closed"
    rnd.closed_at = utcnow()
    rnd.info = {**(rnd.info or {}), "contributions": contributions, "rejected": [r.id for r in rejected]}
    run.config = config
    run.updated_at = utcnow()
    db.flush()
    if run.tokens_done >= config["total_tokens"]:
        run.status = "done"
    else:
        open_round(db, run)
    db.flush()


# ---------- 結果の受領検査 ----------


def check_train_result(db: Session, task: models.Task, base_weight_version, artifact_path):
    """post_result から呼ぶ。基準版が現在の版か(ステイルネス)、Δ ファイルの形式が正しいかを確かめる。
    戻り値: (ok, detail)。ok=False のときタスクは cancelled にしてスライスを戻す。"""
    p = task.payload or {}
    if "run_id" not in p:
        return True, "legacy task"
    run = db.get(models.Run, p["run_id"])
    if run is None or run.status != "running":
        return False, "run is not running"
    if base_weight_version != run.base_version or p.get("base_weight_version") != run.base_version:
        return False, "stale: base version %s != current %s" % (base_weight_version, run.base_version)
    try:
        info = model_cli("check", "--file", Path(settings.storage_dir) / artifact_path, "--kind", "delta",
                         "--model", json.dumps(run.config["model"]))
    except RuntimeError as e:
        return False, str(e)
    if not info.get("ok"):
        return False, info.get("detail", "delta check failed")
    return True, "ok"


def requeue_slice(db: Session, task: models.Task):
    p = task.payload or {}
    run = db.get(models.Run, p.get("run_id")) if "run_id" in p else None
    if run is None:
        return
    config = dict(run.config)
    config["pending_slices"].append({"class": p["client_class"], "shard": p["shard"],
                                     "tok_start": p["tok_start"], "tok_end": p["tok_end"]})
    run.config = config
    task.status = "cancelled"
    task.lease_expires_at = None


def run_summary(db: Session, run: models.Run):
    rounds = db.execute(select(models.Round).where(models.Round.run_id == run.id).order_by(models.Round.number)).scalars().all()
    evals = db.execute(select(models.Result).join(models.Task, models.Task.id == models.Result.task_id)
                       .where(models.Task.type == "eval", models.Task.payload["run_id"].as_integer() == run.id)
                       .order_by(models.Result.id)).scalars().all()
    contrib = {}
    for r in rounds:
        for cid, n in ((r.info or {}).get("contributions") or {}).items():
            contrib[cid] = contrib.get(cid, 0) + n
    return {
        "id": run.id, "name": run.name, "status": run.status, "preset": run.config["preset"],
        "current_round": run.current_round, "base_version": run.base_version,
        "tokens_done": int(run.tokens_done), "total_tokens": run.config["total_tokens"],
        "rounds": [{"number": r.number, "status": r.status, "base_version": r.base_version, "result_version": r.result_version,
                    "tokens": int(r.tokens or 0), "n_results": r.n_results or 0,
                    "opened_at": r.opened_at.isoformat() if r.opened_at else None,
                    "closed_at": r.closed_at.isoformat() if r.closed_at else None,
                    "contributions": (r.info or {}).get("contributions") or {}} for r in rounds],
        "contributions": contrib,
        "evals": [{"round": (db.get(models.Task, e.task_id).payload or {}).get("round"), **(e.metrics or {})} for e in evals],
        "pending_slices": len(run.config.get("pending_slices", [])),
    }
