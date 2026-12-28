# train.py - Lyra-2 SPAN, PTL-2 TEN-FOUR
"""Pretrain SPAN with block-local recomputation and a chunked vocabulary head."""
import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(False)

from data import Tokenizer
from model import Lyra2, Lyra2Config
from optim import Hybrid

RESET = "\033[0m"; BOLD = "\033[1m"
def fg(n): return f"\033[38;5;{n}m"

# amber and teal from the dove mark, so Lyra-2 reads differently from Lyra-1
TEAL, AMBER, INK, DIM, FAINT = 30, 178, 252, 244, 240
GREEN, YELLOW, RED, PANEL = 77, 214, 196, 238
ANSI = re.compile(r"\033\[[0-9;]*m")
SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"


def vislen(s): return len(ANSI.sub("", s))


def pad(s, w):
    gap = w - vislen(s)
    return s + " " * gap if gap > 0 else s


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    s = "█" * full
    if full < width:
        s += parts[int((filled - full) * 8)]
        s += "░" * (width - full - 1)
    return s


def spark(vals, width):
    vals = list(vals)[-width:]
    if len(vals) < 2:
        return fg(DIM) + "·" * width + RESET
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return fg(TEAL) + "".join(BLOCKS[max(0, min(7, int((v - lo) / rng * 7)))] for v in vals) + RESET


def hms(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def vram_state(frac):
    if frac < 0.85: return GREEN, "NORMAL"
    if frac < 0.95: return YELLOW, "HIGH"
    return RED, "CRITICAL"


class Dashboard:
    def __init__(self, cfg, params, target_tokens, tag, enabled=True):
        self.cfg, self.params, self.target, self.tag = cfg, params, target_tokens, tag
        self.enabled = enabled
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=max(10, self.W - 40))
        self.frame = 0
        self.sample = ""
        if enabled:
            sys.stdout.write("\033[?1049h\033[2J\033[?25l"); sys.stdout.flush()

    def panel(self, title, body):
        W = self.W
        rows = [fg(PANEL) + "╭" + fg(AMBER) + BOLD + f"─{title} " + RESET
                + fg(PANEL) + "─" * max(0, W - 4 - len(title)) + "╮" + RESET]
        for line in body:
            rows.append(fg(PANEL) + "│" + RESET + pad(line, W - 2) + fg(PANEL) + "│" + RESET)
        rows.append(fg(PANEL) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return rows

    def draw(self, st, mx, loss, val, best, lr, tps, done, total_h, eta,
             vgb, vtotal, vlive, vresv, vpeak):
        if not self.enabled:
            return
        self.frame += 1
        W = self.W; bw = W - 40
        spin = fg(AMBER) + SPIN[self.frame % len(SPIN)] + RESET
        c = self.cfg
        rows = self.panel(f" LYRA-2 SPAN · {c.n_layer}L/{c.n_head}H/{c.n_embd}d · T{c.block_size} ", [
            f"{fg(DIM)}params{RESET} {fg(INK)}{self.params/1e6:.1f}M{RESET}   "
            f"{fg(DIM)}vocab{RESET} {fg(INK)}{c.vocab_size}{RESET}   "
            f"{fg(DIM)}muon lr{RESET} {fg(INK)}{lr:.2e}{RESET}   {fg(DIM)}{self.tag}{RESET}"])
        frac = st / mx if mx else 0
        rows += self.panel(" PROGRESS ", [
            f"{fg(AMBER)}{bar(frac, bw)}{RESET} {fg(INK)}{frac*100:5.1f}%{RESET}",
            f"{spin} {fg(INK)}step {st:,}/{mx:,}{RESET}   "
            f"{fg(DIM)}tokens{RESET} {fg(INK)}{done/1e9:.3f}B/{self.target/1e9:.2f}B{RESET}",
            f"{fg(DIM)}total{RESET} {fg(INK)}{hms(total_h)}{RESET}   "
            f"{fg(DIM)}ETA{RESET} {fg(INK)}{hms(eta)}{RESET}"])
        lc = GREEN if loss < 2.6 else (YELLOW if loss < 4.0 else RED)
        vs = f"{fg(INK)}{val:.4f}{RESET}" if val is not None else fg(FAINT) + "  -  " + RESET
        rows += self.panel(" METRICS ", [
            f"{fg(DIM)}loss    {RESET} {fg(lc)}{BOLD}{loss:.4f}{RESET}   {spark(self.hist, W - 40)}",
            f"{fg(DIM)}val     {RESET} {vs}   {fg(DIM)}best{RESET} {fg(INK)}{best:.4f}{RESET}   "
            f"{fg(DIM)}speed{RESET} {fg(INK)}{tps/1000:.1f}k tok/s{RESET}"])
        vf = vgb / vtotal if vtotal else 0
        vc, label = vram_state(vf)
        rows += self.panel(" VRAM ", [
            f"{fg(vc)}{bar(vf, bw)}{RESET} {fg(vc)}{BOLD}{vgb:.2f}{RESET}"
            f"{fg(DIM)}/{vtotal:.2f} GB device{RESET}",
            f"{fg(vc)}{BOLD}● {label}{RESET}  {fg(FAINT)}live {vlive:.2f} · "
            f"reserved {vresv:.2f} · peak {vpeak:.2f} GB{RESET}"])
        if self.sample:
            s = self.sample.replace("\n", " ")[: (W - 4) * 3]
            rows += self.panel(" SAMPLE ", [fg(DIM) + s[i:i + W - 4] + RESET
                                            for i in range(0, len(s), W - 4)] or [""])
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()

def _ce_sum(logits, targets):
    return F.cross_entropy(logits.float(), targets, reduction="sum", ignore_index=-100)

_ce_grad = torch.compile(torch.func.grad_and_value(_ce_sum), fullgraph=True, dynamic=False)

class _TiedHead(torch.autograd.Function):
    """Compute both gradients while each chunk's logits are live, before block backward."""

    @staticmethod
    def forward(ctx, h, weight, targets, chunk):
        w = weight.to(h.dtype)
        dh = torch.empty_like(h)
        dw = torch.empty_like(weight)
        total = weight.new_zeros(())
        for i in range(0, len(h), chunk):
            rows = slice(i, i + chunk)
            grad, value = _ce_grad(h[rows] @ w.T, targets[rows])
            total.add_(value)
            torch.mm(grad, w, out=dh[rows])
            # Keep one fp32 accumulator for all 32768 vocabulary rows.
            torch.addmm(dw, grad.T, h[rows], beta=int(i > 0), out_dtype=dw.dtype, out=dw)
        ctx.save_for_backward(dh, dw)
        return total

    @staticmethod
    def backward(ctx, scale):
        dh, dw = ctx.saved_tensors
        return dh * scale, dw * scale, None, None

def chunked_lm_loss(hidden, wte, targets, chunk):
    h, t = hidden.flatten(0, 1), targets.flatten()
    if h.is_cuda and h.dtype == torch.bfloat16 and wte.dtype == torch.float32 and torch.is_grad_enabled():
        loss = _TiedHead.apply(h, wte, t, chunk)
    else:
        w = wte.to(h.dtype)
        loss = sum(_ce_sum(x @ w.T, y) for x, y in zip(h.split(chunk), t.split(chunk)))
    return loss / (t != -100).sum().clamp_min(1)


def save_checkpoint(state, path):
    # Keep the previous checkpoint readable if a write fails or runs out of space.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            torch.save(state, f)
            f.close()
            if path.exists():
                tmp.chmod(path.stat().st_mode & 0o777)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

class Windows:
    def __init__(self, path, block, batch, device):
        self.ids = np.memmap(path, dtype=np.int32, mode="r")
        self.n, self.bs = len(self.ids), block
        assert self.n > block + 2, f"{path} too small for T={block}"
        self.off = np.arange(block + 1, dtype=np.int64)
        self.tokens = torch.empty((batch, block + 1), dtype=torch.long, device=device)

    def get(self, starts=None):
        b = self.tokens.shape[0]
        if starts is None:
            starts = np.random.randint(0, self.n - self.bs - 1, size=(b, 1), dtype=np.int64)
        # A single window supplies both views. Finish the copy before reusing
        # host memory while the previous microbatch is still queued on CUDA.
        self.tokens.copy_(torch.from_numpy(self.ids[starts + self.off]))
        return self.tokens[:, :-1], self.tokens[:, 1:]
def lr_at(step, warmup, total, hi, lo):
    """WSD: linear warmup, long constant phase, cosine cooldown over the last
    20% (the MiniCPM scheduler, Hu et al. 2024; SmolLM2 used the same family).
    The constant phase means an interrupted run is still a usable base: resume
    with a smaller --tokens to enter cooldown whenever the GPU is needed back."""
    if step < warmup:
        return hi * (step + 1) / warmup
    cooldown = max(1, total // 5)
    decay_start = total - cooldown
    if step < decay_start:
        return hi
    p = (step - decay_start) / cooldown
    return lo + 0.5 * (hi - lo) * (1 + math.cos(math.pi * min(p, 1.0)))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/lyra2")
    p.add_argument("--ckpt-dir", default="checkpoints/lyra2_453m")
    p.add_argument("--block-size", type=int, default=Lyra2Config.block_size)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accum-steps", type=int, default=4)
    p.add_argument("--loss-chunk", type=int, default=1024)
    p.add_argument("--tokens", type=float, default=None,
                   help="training token budget; defaults to one pass over the corpus")
    p.add_argument("--muon-lr", type=float, default=0.02)
    p.add_argument("--adam-lr", type=float, default=3e-4)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--ckpt-stride", type=int, default=1)
    p.add_argument("--sample-prompt", default="The capital of France is")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--full-recompute", action="store_true",
                   help="recompute attention and MLP outputs in backward to save VRAM")
    p.add_argument("--fast-fp16", action="store_true",
                   help="experimental FP16 block accumulation with dynamic loss scaling; default BF16")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--benchmark", type=int, default=0, metavar="N",
                   help="time N updates after two warmups without saving checkpoints")
    p.add_argument("--n-layer", type=int, default=Lyra2Config.n_layer)
    p.add_argument("--n-conv", type=int, default=Lyra2Config.n_conv)
    p.add_argument("--n-embd", type=int, default=Lyra2Config.n_embd)
    p.add_argument("--mlp-hidden", type=int, default=Lyra2Config.mlp_hidden)
    p.add_argument("--window", type=int, default=Lyra2Config.window)
    p.add_argument("--head-dim", type=int, default=Lyra2Config.head_dim)
    p.add_argument("--n-kv-head", type=int, default=Lyra2Config.n_kv_head)
    args = p.parse_args()
    if min(args.block_size, args.batch_size, args.accum_steps, args.loss_chunk,
           args.log_every, args.eval_every, args.eval_batches) < 1 or args.benchmark < 0:
        p.error("batch, chunk, length and intervals must be positive; benchmark must be nonnegative")
    if args.benchmark and args.max_steps:
        p.error("choose --benchmark or --max-steps")
    out = Path(args.ckpt_dir)
    best_path, last_path = out / "best.pt", out / "last.pt"
    src = last_path if last_path.exists() else best_path
    if args.resume and not src.exists():
        p.error(f"no checkpoint to resume in {out}")
    if not args.benchmark:
        if src.exists() and not args.resume:
            p.error(f"found {src}; use --resume or choose a new --ckpt-dir")
        out.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.fast_fp16 and dev.type != 'cuda':
        p.error('--fast-fp16 requires CUDA')
    torch.backends.cuda.matmul.allow_fp16_accumulation = args.fast_fp16
    if args.fast_fp16:
        torch.backends.cuda.preferred_blas_library('cublaslt')
    dtype = torch.float16 if args.fast_fp16 else torch.bfloat16
    scaler = torch.amp.GradScaler('cuda', enabled=args.fast_fp16)
    torch.manual_seed(1337)
    if args.benchmark:
        # Compare clocks and kernels on the same corpus windows every run.
        np.random.seed(1337)
    torch.set_float32_matmul_precision("high")

    meta = json.loads((Path(args.data_dir) / "meta.json").read_text())
    corpus_tokens = float(meta["train_tokens"])
    if not args.tokens:
        args.tokens = corpus_tokens
    cfg = Lyra2Config(vocab_size=meta["vocab_size"], block_size=args.block_size,
                      n_layer=args.n_layer, n_conv=args.n_conv, n_embd=args.n_embd,
                      mlp_hidden=args.mlp_hidden, window=args.window,
                      head_dim=args.head_dim, n_kv_head=args.n_kv_head,
                      ckpt_stride=args.ckpt_stride)
    model = Lyra2(cfg).to(dev)
    n = model.num_params()
    tok_step = args.batch_size * args.accum_steps * args.block_size
    total = args.max_steps or max(1, int(args.tokens / tok_step))
    passes = total * tok_step / corpus_tokens
    warmup = max(1, min(2000, total // 50))

    opt = Hybrid(model, args.muon_lr, args.adam_lr, fast_fp16=args.fast_fp16)
    if not args.no_compile:
        model.compile_blocks(full_recompute=args.full_recompute)
    amp = (torch.autocast("cuda", dtype=dtype, cache_enabled=False) if dev.type == "cuda"
           else torch.autocast("cpu", enabled=False))

    tr = Windows(Path(args.data_dir) / "train_ids.bin", args.block_size, args.batch_size, dev)
    va = Windows(Path(args.data_dir) / "val_ids.bin", args.block_size, args.batch_size, dev)
    vrng = np.random.RandomState(1234)
    val_starts = [vrng.randint(0, va.n - args.block_size - 1,
                               size=(args.batch_size, 1), dtype=np.int64)
                  for _ in range(args.eval_batches)]

    tok = Tokenizer(Path(args.data_dir) / "tok.model")
    start, best, prior_secs = 0, float("inf"), 0.0
    t_session = time.time()
    if args.resume:
        c = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
        saved = c.get("cfg", {})
        arch_keys = ("vocab_size", "n_layer", "n_conv", "n_embd", "mlp_hidden",
                     "head_dim", "n_kv_head", "window", "conv_kernel", "block_size")
        mismatch = {k: (saved[k], getattr(cfg, k)) for k in arch_keys
                    if k in saved and saved[k] != getattr(cfg, k)}
        if mismatch:
            # loading a differently shaped checkpoint silently is how 20 hours
            # of compute got lost once; fail loudly instead
            raise SystemExit(f"[lyra2] checkpoint architecture differs: {mismatch}; "
                             "pass matching size flags or start a fresh --ckpt-dir")
        if c.get("tokens_per_step", tok_step) != tok_step:
            p.error(f"resume requires {c['tokens_per_step']} tokens per update")
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["optimizer"])
        if args.fast_fp16 and c.get('scaler'):
            scaler.load_state_dict(c['scaler'])
        start, best = c["step"], c["best_val"]
        prior_secs = float(c.get("train_secs", 0.0))
        print(f"[lyra2] resumed {src.name} at step {start}, {prior_secs/3600:.1f}h already trained")
        del c
        torch.cuda.empty_cache()

    vtotal = torch.cuda.get_device_properties(0).total_memory / 1e9 if dev.type == "cuda" else 1.0
    precision = 'FP16' if args.fast_fp16 else 'BF16' if dev.type == 'cuda' else 'FP32'
    tag = f"b{args.batch_size}×{args.accum_steps} · {precision}"
    dash = Dashboard(cfg, n, total * tok_step, tag, enabled=sys.stdout.isatty() and not args.benchmark)
    print(f"[lyra2] {n:,} params  T={cfg.block_size}  {precision}  {tok_step:,} tok/step  "
          f"{total:,} steps  {total * tok_step / 1e9:.2f}B tokens = {passes:.2f} corpus equivalents "
          f"over {corpus_tokens / 1e9:.2f}B  muon {opt.n_muon:,} / adam {opt.n_adam:,}", flush=True)

    step = start
    stop = False

    def elapsed():
        return prior_secs + (time.time() - t_session)

    def save(path):
        save_checkpoint({"model": model.state_dict(), "optimizer": opt.state_dict(),
                         "scaler": scaler.state_dict(),
                         "step": step, "best_val": best, "cfg": asdict(cfg),
                         "tokens_per_step": tok_step, "train_secs": elapsed()}, path)

    def on_sig(_a, _b):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGINT, on_sig)

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, cnt = 0.0, 0
        for s in val_starts:
            x, y = va.get(s)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                h = model(x)
            tot += chunked_lm_loss(h, model.wte.weight, y, args.loss_chunk).item() * y.numel()
            cnt += y.numel()
        model.train()
        return tot / max(cnt, 1)

    @torch.no_grad()
    def sample():
        model.eval()
        ids = tok.encode(args.sample_prompt)
        idx = torch.tensor([ids], dtype=torch.long, device=dev)
        cache = model.init_cache()
        got = []
        for i in range(min(90, cfg.block_size - len(ids))):
            with amp:
                h = model(idx, cache)
                s = model.head(h[:, -1, :])[0]
            s = s.float()
            seen = torch.unique(idx[0]) if i == 0 else torch.cat(
                (seen, nxt.view(1)))
            v = s[seen]
            s[seen] = torch.where(v > 0, v / 1.15, v * 1.15)
            s = s / 0.7
            kth = torch.topk(s, 40).values[-1]
            s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
            nxt = torch.multinomial(F.softmax(s, -1), 1)
            tid = int(nxt.item())
            if tid in (tok.eos_token_id, tok.user_token_id):
                break
            got.append(tid)
            idx = nxt.view(1, 1)
        model.train()
        return tok.decode(got)

    model.train()
    opt.zero_grad()
    run = torch.zeros((), device=dev)
    update_loss = torch.zeros_like(run)
    nwin = 0
    t_last, ema, shown, val = time.perf_counter(), 0.0, float("nan"), None
    vgb = vlive = vresv = vpeak = 0.0
    last_v = 0.0

    try:
        end = start + 2 + args.benchmark if args.benchmark else total
        if args.benchmark and dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        while step < end and not stop:
            update_loss.zero_()
            for _ in range(args.accum_steps):
                x, y = tr.get()
                with amp:
                    h = model(x)
                if args.fast_fp16:
                    # The tied head needs bf16 inputs for fp32 addmm accumulation
                    # when cuBLAS is using full fp16 accumulation in the blocks.
                    h = h.bfloat16()
                loss = chunked_lm_loss(h, model.wte.weight, y, args.loss_chunk) / args.accum_steps
                scaler.scale(loss).backward()
                update_loss += loss.detach()

            f = lr_at(step, warmup, total, 1.0, 0.1)
            opt.set_lr(args.muon_lr * f, args.adam_lr * f)
            scaler.unscale_(opt.muon)
            scaler.unscale_(opt.adam)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                # Skip both optimizers together. A partially applied step
                # would desynchronize the gates and the matrices.
                opt.zero_grad()
                if not args.fast_fp16 or scaler.get_scale() <= 1 or not torch.isfinite(update_loss):
                    raise FloatingPointError(f'Nonfinite gradient at update {step+1}; resume with BF16')
                scaler.update(new_scale=scaler.get_scale() / 2)
                print(f'[lyra2] overflow: skipped update, loss scale {scaler.get_scale():g}', flush=True)
                continue
            opt.step()
            scaler.update()
            opt.zero_grad()
            run += update_loss
            step += 1
            nwin += 1

            if args.benchmark:
                value = run.item() / nwin
                if not math.isfinite(value):
                    raise FloatingPointError(f"nonfinite loss at step {step}")
                print(f"[benchmark] update {step-start}/{end-start} loss {value:.5f}", flush=True)
                run.zero_(); nwin = 0
                if step == start + 2:
                    t_last = time.perf_counter()
                if step == end:
                    seconds = time.perf_counter() - t_last
                    speed = args.benchmark * tok_step / seconds
                    print(f"[benchmark] {args.benchmark * tok_step:,} tokens in {seconds:.3f}s, "
                          f"{speed:,.0f} tok/s, {corpus_tokens/speed/86400:.2f} days per corpus equivalent")
                    if dev.type == "cuda":
                        print(f"[benchmark] peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, "
                              f"peak reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB")
                    val = evaluate()
                    if not math.isfinite(val):
                        raise FloatingPointError('Nonfinite validation loss')
                    print(f"[benchmark] held-out loss {val:.6f} on {args.eval_batches * args.batch_size * args.block_size:,} tokens")
                continue

            if nwin >= args.log_every or step % args.eval_every == 0 or step == total:
                shown = (run / nwin).item()
                now = time.perf_counter()
                inst = nwin * tok_step / max(now - t_last, 1e-6)
                ema = inst if ema == 0 or step - nwin <= start + args.log_every else 0.9 * ema + 0.1 * inst
                t_last = now
                run.zero_(); nwin = 0
                dash.hist.append(shown)
                if now - last_v >= 5.0 and dev.type == "cuda":
                    free_b, tot_b = torch.cuda.mem_get_info()
                    vgb = (tot_b - free_b) / 1e9
                    vlive = torch.cuda.memory_allocated() / 1e9
                    vresv = torch.cuda.memory_reserved() / 1e9
                    vpeak = torch.cuda.max_memory_allocated() / 1e9
                    last_v = now
                if step % args.eval_every == 0 or step == total:
                    val = evaluate()
                    if val < best:
                        best = val
                        save(best_path)
                    save(last_path)
                    dash.sample = sample()
                    torch.cuda.empty_cache()
                    t_last = time.perf_counter()
                eta = (total - step) * tok_step / max(ema, 1)
                dash.draw(step, total, shown, val, best, args.muon_lr * f, ema,
                          step * tok_step, elapsed(), eta, vgb, vtotal, vlive, vresv, vpeak)
                if not dash.enabled:
                    vs = f"{val:.4f}" if val is not None else "  -  "
                    print(f"step {step:,}/{total:,}  loss {shown:.4f}  val {vs}  "
                          f"best {best:.4f}  {ema/1000:.1f}k tok/s  "
                          f"total {elapsed()/3600:.1f}h  eta {eta/3600:.1f}h  "
                          f"vram {vgb:.2f}GB", flush=True)
    finally:
        dash.close()
    if args.benchmark:
        return
    if start < step < total:
        save(last_path)

    print(f"[lyra2] stopped at {step:,}  best {best:.4f}  total {elapsed()/3600:.1f}h")
    print(f"[sample] {args.sample_prompt}{dash.sample}")


if __name__ == "__main__":
    main()