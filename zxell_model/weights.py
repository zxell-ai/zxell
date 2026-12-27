"""重みファイルと差分 Δ の入出力(サーバとクライアントで共通に使う)。

フェーズ 2 MVP の転送形式は **fp32** に固定する(review28)。review27 では bf16 58MB を想定したが、
グローバル重みに bf16 の Δ をラウンドごとに足し込むと丸め誤差が蓄積し、
「クライアント 1 台の FedAvg = 逐次学習と一致」(E0)の検証が成り立たなくなる。
LAN 内では 116MB の転送は数秒なので、圧縮はフェーズ 3 の実験項目として切り離す。

ファイル形式(torch.save した dict):
  {"format": "zxell-weights-v1", "kind": "weights" | "delta", "config": ModelConfig.to_dict(),
   "tensors": {名前: fp32 tensor}}       ※ lm_head.weight は tok_emb.weight と共有なので含めない
"""

import hashlib
import io

import torch

FORMAT = "zxell-weights-v1"
TIED = "lm_head.weight"   # tok_emb.weight と同じストレージ(config.tie_embeddings)


def strip_tied(state):
    """state_dict から共有ヘッドを除き、fp32 の CPU テンソルにそろえる。"""
    return {k: v.detach().to("cpu", torch.float32).clone() for k, v in state.items() if k != TIED}


def restore_tied(tensors):
    """保存形式 → model.load_state_dict に渡せる dict(共有ヘッドを tok_emb から復元)。"""
    out = dict(tensors)
    if TIED not in out and "tok_emb.weight" in out:
        out[TIED] = out["tok_emb.weight"]
    return out


def pack(tensors, config, kind="weights"):
    buf = io.BytesIO()
    torch.save({"format": FORMAT, "kind": kind, "config": config, "tensors": tensors}, buf)
    return buf.getvalue()


def unpack(data, expect_kind=None):
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if obj.get("format") != FORMAT:
        raise ValueError("unknown weights format: %r" % obj.get("format"))
    if expect_kind and obj.get("kind") != expect_kind:
        raise ValueError("expected %s, got %s" % (expect_kind, obj.get("kind")))
    return obj


def save_file(path, tensors, config, kind="weights"):
    data = pack(tensors, config, kind)
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def load_file(path, expect_kind=None):
    with open(path, "rb") as f:
        return unpack(f.read(), expect_kind)


def delta(after, before):
    """Δ = after − before(両方とも strip_tied 済みの fp32 dict)。"""
    return {k: after[k] - before[k] for k in before}


def delta_norm(d):
    return float(torch.sqrt(sum((v.double() ** 2).sum() for v in d.values())))


def apply_deltas(base, deltas, weights):
    """FedAvg: base + Σ_i w_i · Δ_i(w_i は合計 1 に正規化する)。"""
    total = float(sum(weights))
    out = {k: v.clone() for k, v in base.items()}
    for d, w in zip(deltas, weights):
        f = w / total
        for k in out:
            out[k].add_(d[k], alpha=f)
    return out


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()
