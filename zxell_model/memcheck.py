"""memcheck.py — 局所学習 1 タスク分のピーク VRAM と速度を、合成データで短く測る。

1050(2GB)に S が載るかの実測用。シャードもサーバも要らない(トークンは乱数)。
使い方(Windows でも同じ):
  python memcheck.py --preset S --dtype fp16 --batch 8 --grad-accum 4 --steps 20 --loss-chunk-tokens 512
  python memcheck.py --preset S --dtype bf16 --batch 32 --steps 20            # 3060 の large 相当
出力は 1 行の JSON: peak_alloc_mb(テンソル実体の最大)、peak_reserved_mb(キャッシュ込み、nvidia-smi に近い)、tok_per_s。
OOM なら "oom": true を返す(batch を半分にして --grad-accum を倍にする)。
"""
import argparse
import json
import time

import torch

from config import PRESETS
from local_train import _autocast
from model import GPT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="S")
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=0, help="0 なら preset の ctx")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--loss-chunk-tokens", type=int, default=0, help="損失計算のチャンク(トークン数)。0 なら既定(4 系列分 = 4×ctx)。2GB の GPU は 512 程度")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--grad-checkpoint", action="store_true", help="各 Block を再計算して活性を持たない(2GB GPU 向け)")
    ap.add_argument("--cpu-optimizer", action="store_true",
                    help="AdamW の状態と fp32 マスター重みを CPU に置く(GPU には重みと勾配だけ: 2GB GPU 向けの実験)")
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    ctx = args.ctx or cfg.ctx
    device = torch.device(args.device)
    out = {"preset": args.preset, "params": None, "dtype": args.dtype, "batch": args.batch, "grad_accum": args.grad_accum,
           "ctx": ctx, "steps": args.steps, "device": str(device), "torch": torch.__version__}
    if device.type == "cuda":
        out["gpu"] = torch.cuda.get_device_name(device)
        out["vram_total_mb"] = round(torch.cuda.get_device_properties(device).total_memory / 2**20)
        free, total = torch.cuda.mem_get_info(device)   # CUDA コンテキスト生成後、テンソル確保前にドライバから見た空き
        out["free_mb_before"] = round(free / 2**20)
        torch.cuda.reset_peak_memory_stats(device)

    try:
        model = GPT(cfg).to(device)
        if args.loss_chunk_tokens:
            model.loss_chunk_tokens = args.loss_chunk_tokens
        out["loss_chunk_tokens"] = model.loss_chunk_tokens or 4 * ctx
        model.grad_checkpoint = bool(args.grad_checkpoint)
        out["grad_checkpoint"] = model.grad_checkpoint
        out["params"] = model.num_params()
        model.train()
        ac_dtype = _autocast(device, args.dtype)
        scaler = torch.amp.GradScaler("cuda") if ac_dtype == torch.float16 else None
        params = list(model.parameters())
        if args.cpu_optimizer:
            # マスター重みと AdamW 状態(計 348MB@S)を CPU に。毎ステップ勾配を CPU へ、更新後の重みを GPU へ戻す(116MB ずつ)
            master = [p.detach().to("cpu", copy=True).float() for p in params]
            for m_ in master:
                m_.grad = torch.zeros_like(m_)
            opt = torch.optim.AdamW(master, lr=1e-4, betas=(0.9, 0.95))
            scaler = None
            loss_scale = 2.0 ** 16 if ac_dtype == torch.float16 else 1.0   # 手製の動的ロススケール
            good_steps = 0
        else:
            opt = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.95), fused=(device.type == "cuda"))
        out["cpu_optimizer"] = bool(args.cpu_optimizer)
        gen = torch.Generator(device="cpu").manual_seed(0)
        skipped = 0
        t0 = None
        for step in range(args.steps):
            if step == 2:  # ウォームアップ 2 ステップは速度に含めない
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.time()
            for _ in range(args.grad_accum):
                x = torch.randint(0, cfg.vocab_size, (args.batch, ctx), generator=gen).to(device)
                y = torch.randint(0, cfg.vocab_size, (args.batch, ctx), generator=gen).to(device)
                with torch.autocast(device_type=device.type, dtype=ac_dtype, enabled=ac_dtype is not None):
                    _, loss = model(x, y)
                if scaler:
                    scaler.scale(loss / args.grad_accum).backward()
                elif args.cpu_optimizer:
                    (loss / args.grad_accum * loss_scale).backward()
                else:
                    (loss / args.grad_accum).backward()
            if args.cpu_optimizer:
                finite = all(torch.isfinite(p.grad).all().item() for p in params if p.grad is not None)
                if not finite:          # fp16 のオーバーフロー: このステップは捨ててスケールを半分に
                    loss_scale /= 2; good_steps = 0; skipped += 1
                else:
                    for p, m_ in zip(params, master):
                        m_.grad.copy_(p.grad, non_blocking=True)
                    if loss_scale != 1.0:
                        for m_ in master:
                            m_.grad.div_(loss_scale)
                    torch.nn.utils.clip_grad_norm_(master, 1.0)
                    opt.step()
                    for p, m_ in zip(params, master):
                        p.data.copy_(m_, non_blocking=True)
                    good_steps += 1
                    if good_steps % 1000 == 0:
                        loss_scale *= 2
                for p in params:
                    p.grad = None
            else:
                if scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        measured = max(args.steps - 2, 1)
        elapsed = time.time() - (t0 or time.time())
        out["tok_per_s"] = round(measured * args.batch * args.grad_accum * ctx / max(elapsed, 1e-6))
        out["sec_per_step"] = round(elapsed / measured, 3)
        out["oom"] = False
        out["skipped_steps"] = skipped
    except torch.OutOfMemoryError as e:
        out["oom"] = True
        out["oom_msg"] = str(e).split("\n")[0][:300]
    if device.type == "cuda":
        out["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
        out["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(device) / 2**20)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
