"""クライアントの局所学習(フェーズ 2)。train.py のループを「タスク 1 個分」の関数にしたもの。

サーバから受け取った基準重み W_t と train タスク(シャード名・トークン範囲・ステップ数・lr の
決め方)で H ステップ学習し、Δ = W' − W_t と統計を返す。optimizer(AdamW)の状態は
クライアントがラウンドをまたいで保持する(client_state として受け渡す — DiLoCo と同じ流儀)。

lr はグローバル消費トークン数 g から決める(ベースラインと同じ形):
  g < warmup_tokens         : peak · g / warmup_tokens
  それ以降 cosine で peak → peak·min_ratio(total_tokens で到達)

タスク payload(train)の例:
  {"shard": "train_017.bin", "tok_start": 0, "tok_end": 50000000,
   "steps": 1530, "batch": 32, "grad_accum": 1, "ctx": 1024, "dtype": "bf16", "seed": 12345,
   "lr": {"peak": 6e-4, "min_ratio": 0.1, "warmup_tokens": 16384000,
          "total_tokens": 2949120000, "global_tokens_at_start": 583000000}}
"""

import math
import time
from pathlib import Path

import numpy as np
import torch

from config import ModelConfig
from data import evaluate, load_shard
from model import GPT
from weights import delta, delta_norm, restore_tied, strip_tied


def lr_at_tokens(g, lr):
    if g < lr["warmup_tokens"]:
        return lr["peak"] * (g + 1) / lr["warmup_tokens"]
    if g >= lr["total_tokens"]:
        return lr["peak"] * lr["min_ratio"]
    p = (g - lr["warmup_tokens"]) / max(1, lr["total_tokens"] - lr["warmup_tokens"])
    return lr["peak"] * (lr["min_ratio"] + (1 - lr["min_ratio"]) * 0.5 * (1 + math.cos(math.pi * p)))


class RangeSampler:
    """1 シャードのトークン範囲 [tok_start, tok_end) を、ctx 刻みの窓(長さ ctx+1)に切ってシャッフルし、重複なしで配る。

    以前は毎回ランダムな開始位置を引いていた(復元抽出)。1 タスク = シャード 1 個分(50M トークン)を 50M トークン分
    引くと約 37% の位置は一度も使われず約 26% は 2 回以上使われ、ラウンド内で「見たデータ」の学習 loss が下がる一方 val が悪くなる
    (E0 ラウンド 5: val 62.3 vs ベースライン 58.6)。ベースラインの TrainSampler は 5.5B トークン全体から引くので
    実質重複なし。それに合わせて 1 パス目は全窓を 1 回ずつ使い、窓が尽きたら位置をずらして次のパスに入る。"""

    def __init__(self, shard_path, tok_start, tok_end, ctx, seed):
        self.data = load_shard(shard_path)
        self.lo = max(0, tok_start)
        self.hi = min(len(self.data), tok_end)
        self.ctx = ctx
        assert self.hi - self.lo > ctx + 1, "token range too small for ctx"
        self.rng = np.random.default_rng(seed)
        self.n_windows = (self.hi - self.lo - 1) // ctx     # 開始位置 lo + k*ctx、k < n_windows なら k*ctx + ctx + 1 <= hi - lo
        self.passes = 0
        self._new_pass()

    def _new_pass(self):
        # 2 パス目以降は窓の境界を 0..ctx-1 ずらす(同じ窓の繰り返しを避ける)。1 パス目はずらさない
        self.shift = 0 if self.passes == 0 else int(self.rng.integers(0, self.ctx))
        n = self.n_windows - (1 if self.shift else 0)
        self.order = self.rng.permutation(n)
        self.pos = 0
        self.passes += 1

    def batch(self, batch_size, device):
        xs, ys = [], []
        for _ in range(batch_size):
            if self.pos >= len(self.order):
                self._new_pass()
            s = self.lo + self.shift + int(self.order[self.pos]) * self.ctx
            self.pos += 1
            chunk = torch.from_numpy(self.data[s:s + self.ctx + 1].astype(np.int64))
            xs.append(chunk[:-1])
            ys.append(chunk[1:])
        return torch.stack(xs).to(device, non_blocking=True), torch.stack(ys).to(device, non_blocking=True)


def _autocast(device, dtype):
    if device.type != "cuda" or dtype == "fp32":
        return None
    return torch.bfloat16 if dtype == "bf16" else torch.float16


def run_local_training(config, base_tensors, task, shards_dir, device, client_state=None, log=print):
    """1 タスク分の局所学習。戻り値: (delta_tensors, metrics, new_client_state)。

    config: ModelConfig / base_tensors: strip_tied 済み fp32 dict(W_t)
    client_state: 前ラウンドから持ち越す {"optimizer": state_dict, "config": ...}(無ければ新規)
    """
    device = torch.device(device)
    model = GPT(config).to(device)
    model.load_state_dict(restore_tied(base_tensors))
    if task.get("loss_chunk_tokens"):
        model.loss_chunk_tokens = int(task["loss_chunk_tokens"])
    if task.get("grad_checkpoint"):
        model.grad_checkpoint = True
    model.train()
    ac_dtype = _autocast(device, task.get("dtype", "bf16"))
    scaler = torch.amp.GradScaler("cuda") if ac_dtype == torch.float16 else None

    params = list(model.parameters())
    cpu_opt = bool(task.get("cpu_optimizer"))
    if cpu_opt:
        # 2GB GPU 向け: fp32 マスター重みと AdamW 状態(S で 348MB)を CPU に置き、GPU には重みと勾配だけを残す。
        # 毎ステップ勾配を CPU へ、更新後の重みを GPU へ戻す(S で 116MB ずつ、数十 ms)。fp16 の GradScaler とは併用しない
        if scaler is not None:
            raise ValueError("cpu_optimizer は fp16 と併用できません(dtype は fp32 か bf16 に)")
        master = [p.detach().to("cpu", copy=True).float() for p in params]
        opt_params = master
    else:
        opt_params = params
    decay = [p for p in opt_params if p.dim() >= 2]
    no_decay = [p for p in opt_params if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": task.get("wd", 0.1)},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=task["lr"]["peak"], betas=(0.9, 0.95), fused=(device.type == "cuda" and not cpu_opt))
    if client_state and client_state.get("optimizer") and client_state.get("config") == config.to_dict():
        try:
            opt.load_state_dict(client_state["optimizer"])
        except Exception as e:  # noqa: BLE001 - 持ち越し状態が壊れていても学習は続ける
            log("client_state の optimizer を読めないため新規に始めます: %s" % e)

    sampler = RangeSampler(Path(shards_dir) / task["shard"], task["tok_start"], task["tok_end"], task["ctx"], task["seed"])
    batch, accum, ctx = task["batch"], task.get("grad_accum", 1), task["ctx"]
    tokens_per_step = batch * accum * ctx
    g0 = task["lr"]["global_tokens_at_start"]
    losses = []
    t0 = time.time()
    for step in range(task["steps"]):
        lr = lr_at_tokens(g0 + step * tokens_per_step, task["lr"])
        for grp in opt.param_groups:
            grp["lr"] = lr
        loss_acc = 0.0
        for _ in range(accum):
            x, y = sampler.batch(batch, device)
            with torch.autocast(device_type=device.type, dtype=ac_dtype, enabled=ac_dtype is not None):
                _, loss = model(x, y)
            if scaler:
                scaler.scale(loss / accum).backward()
            else:
                (loss / accum).backward()
            loss_acc += loss.item() / accum
        if cpu_opt:
            for p, m in zip(params, master):
                m.grad = p.grad.to("cpu")
            torch.nn.utils.clip_grad_norm_(master, task.get("clip", 1.0))
            opt.step()
            for p, m in zip(params, master):
                p.data.copy_(m, non_blocking=True)
            for p in params:
                p.grad = None
        else:
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), task.get("clip", 1.0))
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
        losses.append(loss_acc)
        if (step + 1) % max(1, task["steps"] // 10) == 0 or step == 0:
            log("local step %d/%d loss %.4f lr %.2e" % (step + 1, task["steps"], loss_acc, lr))

    elapsed = time.time() - t0
    after = strip_tied(model.state_dict())
    d = delta(after, base_tensors)
    metrics = {
        "tokens": task["steps"] * tokens_per_step, "steps": task["steps"],
        "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
        "loss_mean": round(float(np.mean(losses)), 4),
        "elapsed_s": round(elapsed, 1), "tok_per_s": round(task["steps"] * tokens_per_step / max(elapsed, 1e-6)),
        "delta_norm": round(delta_norm(d), 4), "device": str(device),
        "dtype": task.get("dtype", "bf16"), "cpu_optimizer": cpu_opt,
        "grad_checkpoint": bool(model.grad_checkpoint), "loss_chunk_tokens": model.loss_chunk_tokens,
    }
    new_state = {"optimizer": opt.state_dict(), "config": config.to_dict()}
    return d, metrics, new_state


def run_eval_task(config, tensors, task, shards_dir, device):
    """eval タスク: 指定分割(val / test)の言語別 PPL。"""
    device = torch.device(device)
    model = GPT(config).to(device)
    model.load_state_dict(restore_tied(tensors))
    shard = Path(shards_dir) / ("%s_000.bin" % task.get("split", "val"))
    ac = _autocast(device, task.get("dtype", "bf16"))
    res = evaluate(model, shard, config.ctx, device, batch_size=task.get("batch", 8),
                   max_tokens=task.get("max_tokens", 1_000_000), autocast_dtype=ac)
    return {"split": task.get("split", "val"), "weight_version": task.get("weight_version"),
            **{k: round(v["ppl"], 3) for k, v in res.items()},
            "tokens_evaluated": res["all"]["tokens"]}


def fresh_init_tensors(config, seed):
    """ラウンド 0 の初期重み(サーバがゼロから作る。ベースラインと同じ初期化規則)。"""
    torch.manual_seed(seed)
    model = GPT(config)
    return strip_tied(model.state_dict())


def config_from_task(task):
    return ModelConfig.from_dict(task["model"])
