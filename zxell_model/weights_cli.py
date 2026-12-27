"""サーバから呼ぶ重み操作 CLI(rounds.py がサブプロセスで実行する)。

サーバ(zxell_server)と zxell_model は別プロセスに分ける: どちらにも config.py があり同一プロセスで
import すると衝突するのと、サーバの実行環境に torch を持ち込まないため。重み 1 個の生成・集約は
CPU で 1 秒前後なので、プロセス起動の数百 ms は問題にならない。

サブコマンド(結果は JSON を標準出力に 1 行):
  preset-config --preset S [--model '{"ctx":512}']          → {"model": {...}}
  init      --preset S --seed N --out W0.pt [--model ...]   → {"sha256", "size", "model"}
  aggregate --base Wt.pt --out Wt1.pt --delta path:weight … → {"sha256", "size", "n", "total_weight"}
  check     --file delta.pt --kind delta [--model '{...}']  → {"ok": true/false, "detail", "norm"}
"""

import argparse
import json
import sys

import weights as W
from config import PRESETS, ModelConfig
from local_train import fresh_init_tensors


def _model_cfg(args):
    cfg = PRESETS[args.preset].to_dict()
    if getattr(args, "model", None):
        cfg.update(json.loads(args.model))
    return ModelConfig(**cfg)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preset-config"); p.add_argument("--preset", default="S"); p.add_argument("--model", default="")
    p = sub.add_parser("init"); p.add_argument("--preset", default="S"); p.add_argument("--model", default="")
    p.add_argument("--seed", type=int, required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("aggregate"); p.add_argument("--base", required=True); p.add_argument("--out", required=True)
    p.add_argument("--delta", action="append", default=[], help="path:weight")
    p = sub.add_parser("check"); p.add_argument("--file", required=True); p.add_argument("--kind", default="delta")
    p.add_argument("--model", default="")
    args = ap.parse_args()

    if args.cmd == "preset-config":
        print(json.dumps({"model": _model_cfg(args).to_dict()}))
    elif args.cmd == "init":
        cfg = _model_cfg(args)
        tensors = fresh_init_tensors(cfg, args.seed)
        digest = W.save_file(args.out, tensors, cfg.to_dict(), kind="weights")
        import os
        print(json.dumps({"sha256": digest, "size": os.path.getsize(args.out), "model": cfg.to_dict()}))
    elif args.cmd == "aggregate":
        base = W.load_file(args.base, expect_kind="weights")
        deltas, wts = [], []
        for spec in args.delta:
            path, w = spec.rsplit(":", 1)
            obj = W.load_file(path, expect_kind="delta")
            if obj["config"] != base["config"]:
                print(json.dumps({"error": "delta config mismatch: %s" % path})); sys.exit(2)
            deltas.append(obj["tensors"]); wts.append(float(w))
        new = W.apply_deltas(base["tensors"], deltas, wts) if deltas else base["tensors"]
        digest = W.save_file(args.out, new, base["config"], kind="weights")
        import os
        print(json.dumps({"sha256": digest, "size": os.path.getsize(args.out), "n": len(deltas), "total_weight": sum(wts)}))
    elif args.cmd == "check":
        try:
            obj = W.load_file(args.file, expect_kind=args.kind)
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"ok": False, "detail": "bad file: %s" % e})); return
        if args.model and obj["config"] != json.loads(args.model):
            print(json.dumps({"ok": False, "detail": "config mismatch"})); return
        print(json.dumps({"ok": True, "detail": "ok", "norm": W.delta_norm(obj["tensors"]) if args.kind == "delta" else None,
                          "n_tensors": len(obj["tensors"])}))


if __name__ == "__main__":
    main()
