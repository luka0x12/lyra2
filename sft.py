# sft.py - instruction tuning on the packed, masked SFT corpus
"""Loads a checkpoint, trains on assistant tokens only (mask 0 rows become
target -100), and saves the result next to the base checkpoints.

Run after sft_data.py:
  python sft.py                       # 2 epochs over sft_train.bin
  python sft.py --out checkpoints/lyra2_453m/instruct.pt --epochs 1 --fast-fp16
"""
import argparse
import math
import re
import signal
import shutil
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import Tokenizer
from model import Lyra2, Lyra2Config
from optim import Hybrid
from train import chunked_lm_loss, save_checkpoint


class MaskedWindows:
    """Same gather-and-pin pipeline as train.Windows, plus the mask plane.
    The mask shifts with the targets: position t is supervised when the
    token being predicted (ids[t+1]) is an assistant token."""

    def __init__(self, bin_path, mask_path, block, batch, device):
        self.ids = np.memmap(bin_path, dtype=np.int32, mode="r")
        self.mask = np.memmap(mask_path, dtype=np.uint8, mode="r")
        assert len(self.ids) == len(self.mask)
        self.n, self.bs = len(self.ids), block
        assert self.n > block + 2
        self.off = np.arange(block, dtype=np.int64)
        if device.type == "cuda":
            self.hx = torch.empty((batch, block), dtype=torch.long).pin_memory()
            self.hy = torch.empty_like(self.hx).pin_memory()
        else:
            self.hx = torch.empty((batch, block), dtype=torch.long)
            self.hy = torch.empty_like(self.hx)
        self.dx = torch.empty((batch, block), dtype=torch.long, device=device)
        self.dy = torch.empty_like(self.dx)

    def get(self, starts=None):
        b = self.hx.shape[0]
        if starts is None:
            starts = np.random.randint(0, self.n - self.bs - 1, size=(b, 1), dtype=np.int64)
        idx = starts + self.off
        np.copyto(self.hx.numpy(), self.ids[idx])
        y = self.ids[idx + 1]
        m = self.mask[idx + 1]
        y = np.where(m != 0, y, -100)
        np.copyto(self.hy.numpy(), y)
        self.dx.copy_(self.hx, non_blocking=True)
        self.dy.copy_(self.hy, non_blocking=True)
        return self.dx, self.dy

RESET = "\033[0m"
BOLD = "\033[1m"

def fg(number):
    return f"\033[38;5;{number}m"

# sky blue and violet, deliberately distinct from train.py's teal and amber
ACCENT, VIOLET, INK, DIM, FAINT = 75, 141, 255, 246, 241
GREEN, YELLOW, RED, PANEL = 79, 220, 203, 240
ANSI = re.compile(r"\033\[[0-9;]*m")
SPIN = "⠋⠙⠹⠸⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"
SAMPLE_PROMPTS = (
    "Who are you?",
    "What is the capital of France?",
    "When did YouTube start?",
    "Ćao, kako si?",
    "Koji je glavni grad Srbije?",
)


def vislen(text):
    return len(ANSI.sub("", text))


def clip(text, width):
    if vislen(text) <= width:
        return text
    out = []
    visible = 0
    index = 0
    while index < len(text):
        if text[index] == "\033":
            match = ANSI.match(text, index)
            if match:
                out.append(match.group(0))
                index = match.end()
                continue
        if visible >= width - 1:
            break
        out.append(text[index])
        visible += 1
        index += 1
    return "".join(out) + "…" + RESET


def pad(text, width):
    gap = width - vislen(text)
    return text + " " * gap if gap > 0 else text


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    filled = frac * width
    full = int(filled)
    parts = " ▏▎▍▌▋▊▉█"
    out = "█" * full
    if full < width:
        out += parts[int((filled - full) * 8)]
        out += "░" * (width - full - 1)
    return out


def spark(values, width):
    values = [value for value in values if math.isfinite(value)][-width:]
    if len(values) < 2:
        return fg(DIM) + "·" * width + RESET
    lowest, highest = min(values), max(values)
    span = (highest - lowest) or 1.0
    return fg(VIOLET) + "".join(
        BLOCKS[max(0, min(7, int((value - lowest) / span * 7)))] for value in values
    ) + RESET


def hms(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}h {(seconds % 3600) // 60:02d}m"


def fmt_tokens(count):
    if count >= 1e9:
        return f"{count / 1e9:.2f}B"
    if count >= 1e6:
        return f"{count / 1e6:.2f}M"
    if count >= 1e3:
        return f"{count / 1e3:.1f}k"
    return f"{count:.0f}"


def fmt_speed(tokens_per_sec):
    if tokens_per_sec >= 1000:
        return f"{tokens_per_sec / 1000:.1f}k"
    return f"{tokens_per_sec:.0f}"


def vram_state(frac):
    if frac < 0.85:
        return GREEN, "NORMAL"
    if frac < 0.95:
        return YELLOW, "HIGH"
    return RED, "CRITICAL"


class SFTDashboard:
    def __init__(self, cfg, params, base_name, precision, batch_size, tok_step,
                 n_windows, epochs, enabled=True, title="LYRA-2 SFT",
                 data_unit="win", config_line=None, val_label="val",
                 sample_title="SFT SAMPLE"):
        self.cfg = cfg
        self.params = params
        self.base_name = base_name
        self.precision = precision
        self.batch_size = batch_size
        self.tok_step = tok_step
        self.n_windows = n_windows
        self.epochs = epochs
        self.enabled = enabled
        self.title = title
        self.data_unit = data_unit
        self.config_line = config_line
        self.val_label = val_label
        self.sample_title = sample_title
        self.W = max(60, min(shutil.get_terminal_size().columns - 2, 78))
        self.hist = deque(maxlen=max(10, self.W - 20))
        self.frame = 0
        self.sample_prompt = SAMPLE_PROMPTS[0]
        self.sample = None
        if enabled:
            sys.stdout.write("\033[?1049h\033[2J\033[?25l")
            sys.stdout.flush()

    def panel(self, title, body):
        width = self.W
        rows = [
            fg(PANEL) + "╭" + fg(ACCENT) + BOLD + f"─{title} " + RESET
            + fg(PANEL) + "─" * max(0, width - 4 - len(title)) + "╮" + RESET
        ]
        for line in body:
            rows.append(
                fg(PANEL) + "│" + RESET + pad(clip(line, width - 2), width - 2)
                + fg(PANEL) + "│" + RESET
            )
        rows.append(fg(PANEL) + "╰" + "─" * (width - 2) + "╯" + RESET)
        return rows

    def draw(self, *, step, total, loss, val, best, lr, speed, tokens, total_tokens,
             elapsed_s, eta_s, vram, epoch, epochs, windows, total_windows):
        if not self.enabled:
            return
        self.frame += 1
        width = self.W
        cfg = self.cfg
        spin = fg(ACCENT) + SPIN[self.frame % len(SPIN)] + RESET
        config_line = self.config_line or (
            f"b{self.batch_size}×T{cfg.block_size} · {self.tok_step:,} tok/step · "
            f"{self.n_windows:,} windows · {self.epochs:g} epochs")
        rows = self.panel(
            f" {self.title} · {cfg.n_layer}L/{cfg.n_head}H/{cfg.n_embd}d · T{cfg.block_size} ",
            [
                f"{fg(DIM)}params{RESET} {fg(INK)}{self.params / 1e6:.1f}M{RESET}   "
                f"{fg(DIM)}vocab{RESET} {fg(INK)}{cfg.vocab_size:,}{RESET}   "
                f"{fg(DIM)}{self.precision} · {self.base_name}{RESET}",
                f"{fg(DIM)}{config_line}{RESET}",
            ],
        )
        frac = step / total if total else 0.0
        bar_width = max(10, width - 10)
        rows += self.panel(" PROGRESS ", [
            f"{fg(ACCENT)}{bar(frac, bar_width)}{RESET} {fg(INK)}{frac * 100:5.1f}%{RESET}",
            f"{spin} {fg(INK)}step {step:,}/{total:,}{RESET}   "
            f"{fg(DIM)}epoch{RESET} {fg(INK)}{epoch:.2f}/{epochs:.2f}{RESET}   "
            f"{fg(DIM)}{self.data_unit}{RESET} {fg(INK)}{windows:,}/{total_windows:,}{RESET}",
            f"{fg(DIM)}tokens{RESET} {fg(INK)}{fmt_tokens(tokens)}/{fmt_tokens(total_tokens)}{RESET}   "
            f"{fg(DIM)}total{RESET} {fg(INK)}{hms(elapsed_s)}{RESET}   "
            f"{fg(DIM)}ETA{RESET} {fg(INK)}{hms(eta_s)}{RESET}",
        ])
        loss_color = GREEN if loss < 2.2 else (YELLOW if loss < 3.5 else RED)
        val_text = f"{fg(INK)}{val:.4f}{RESET}" if val is not None else fg(FAINT) + "  -  " + RESET
        best_text = f"{fg(INK)}{best:.4f}{RESET}" if math.isfinite(best) else fg(FAINT) + "  -  " + RESET
        rows += self.panel(" METRICS ", [
            f"{fg(DIM)}loss    {RESET} {fg(loss_color)}{BOLD}{loss:.4f}{RESET}   "
            f"{spark(self.hist, max(8, width - 20))}",
            f"{fg(DIM)}{self.val_label}{RESET} {val_text}  {fg(DIM)}best{RESET} {best_text}  "
            f"{fg(DIM)}speed{RESET} {fg(INK)}{fmt_speed(speed)} tok/s{RESET}  "
            f"{fg(DIM)}lr{RESET} {fg(INK)}{lr:.2e}{RESET}",
        ])
        vgb, vtotal, vlive, vresv, vpeak = vram
        if vtotal > 0:
            vfrac = vgb / vtotal
            vcolor, label = vram_state(vfrac)
            vram_line = (
                f"{fg(vcolor)}{bar(vfrac, max(8, width - 24))}{RESET} "
                f"{fg(vcolor)}{BOLD}{vgb:.2f}{RESET}{fg(DIM)}/{vtotal:.2f} GB device{RESET}"
            )
            vram_detail = (
                f"{fg(vcolor)}{BOLD}● {label}{RESET}  "
                f"{fg(FAINT)}live {vlive:.2f} · reserved {vresv:.2f} · peak {vpeak:.2f} GB{RESET}"
            )
        else:
            vram_line = f"{fg(FAINT)}CPU run · no CUDA VRAM{RESET}"
            vram_detail = (
                f"{fg(DIM)}● CPU{RESET}  "
                f"{fg(FAINT)}live 0.00 · reserved 0.00 · peak 0.00 GB{RESET}"
            )
        rows += self.panel(" VRAM ", [vram_line, vram_detail])
        question = f"{fg(DIM)}Q:{RESET} {fg(INK)}{self.sample_prompt}{RESET}"
        if self.sample is None:
            sample_body = [question, f"{fg(FAINT)}A: waiting for first evaluation...{RESET}"]
        else:
            answer_text = " ".join(self.sample.split())
            if not answer_text:
                answer_lines = [f"{fg(FAINT)}A: (empty){RESET}"]
            else:
                answer_width = max(20, width - 6)
                chunks = [
                    answer_text[index:index + answer_width]
                    for index in range(0, min(len(answer_text), answer_width * 2), answer_width)
                ]
                answer_lines = [f"{fg(DIM)}A:{RESET} {fg(INK)}{chunks[0]}{RESET}"]
                for chunk in chunks[1:]:
                    answer_lines.append(f"   {fg(INK)}{chunk}{RESET}")
            sample_body = [question] + answer_lines
        rows += self.panel(f" {self.sample_title} ", sample_body)
        sys.stdout.write("\033[H" + "\n".join(rows) + "\n\033[J")
        sys.stdout.flush()

    def close(self):
        if self.enabled:
            sys.stdout.write(RESET + "\033[?25h\033[?1049l")
            sys.stdout.flush()


def build_schedule(n_tokens, block, batch, epochs, seed):
    """Deterministic per-epoch shuffle of non-overlapping packed windows."""
    if n_tokens <= block + 2:
        raise ValueError(f"token stream too small: {n_tokens:,} tokens for block {block}")
    if batch < 1:
        raise ValueError("batch must be >= 1")
    if epochs <= 0:
        raise ValueError("epochs must be > 0")
    n_windows = (n_tokens - 1) // block
    total_windows = max(1, int(epochs * n_windows + 0.5))
    chunks = []
    remaining = total_windows
    epoch_index = 0
    while remaining > 0:
        rng = np.random.RandomState((seed + epoch_index) & 0x7FFFFFFF)
        permutation = rng.permutation(n_windows).astype(np.int64)
        take = min(remaining, n_windows)
        chunks.append(permutation[:take])
        remaining -= take
        epoch_index += 1
    window_order = np.concatenate(chunks)
    padded = (-len(window_order)) % batch
    if padded:
        window_order = np.concatenate([window_order, window_order[-padded:]])
    starts = window_order.reshape(-1, batch, 1) * block
    return starts, n_windows, total_windows, padded


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/lyra2")
    p.add_argument("--ckpt-dir", default="checkpoints/lyra2_453m")
    p.add_argument("--base", default=None, help="checkpoint to start from")
    p.add_argument("--out", default=None,
                   help="output checkpoint path (default: <ckpt-dir>/instruct.pt)")
    p.add_argument("--block-size", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--muon-lr", type=float, default=2e-3)
    p.add_argument("--adam-lr", type=float, default=3e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--loss-chunk", type=int, default=1024)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--ckpt-stride", type=int, default=1)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-dashboard", action="store_true")
    p.add_argument("--fast-fp16", action="store_true",
                   help="fast FP16 block accumulation with dynamic loss scaling; default BF16")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true",
                   help="allow a fresh run to replace an existing --out checkpoint")
    args = p.parse_args()

    if min(args.block_size, args.batch_size, args.loss_chunk,
           args.eval_every, args.log_every) < 1:
        p.error("block-size, batch-size, loss-chunk, eval-every and log-every must be >= 1")
    if args.epochs <= 0 or args.warmup < 0:
        p.error("epochs must be > 0 and warmup must be >= 0")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.fast_fp16 and dev.type != "cuda":
        p.error("--fast-fp16 requires CUDA")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.matmul.allow_fp16_accumulation = args.fast_fp16
    if args.fast_fp16:
        torch.backends.cuda.preferred_blas_library("cublaslt")
    dtype = torch.float16 if args.fast_fp16 else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=args.fast_fp16)
    out = Path(args.ckpt_dir)
    out_path = (Path(args.out) if args.out else out / "instruct.pt").resolve()
    base = Path(args.base) if args.base else (
        out / "best.pt" if (out / "best.pt").exists() else out / "last.pt")
    src = out_path if args.resume else base
    if not src.exists():
        raise SystemExit(f"no checkpoint at {src}; pretrain first")
    if not args.resume:
        if out_path == base.resolve():
            p.error(f"refusing to overwrite base checkpoint {base}; pass a distinct --out")
        if out_path.exists() and not args.overwrite:
            p.error(f"output {out_path} already exists; pass --out, --resume, or --overwrite")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
    fields = Lyra2Config.__dataclass_fields__
    cfg = Lyra2Config(**{k: c["cfg"][k] for k in fields})
    cfg.block_size = max(cfg.block_size, args.block_size)
    cfg.ckpt_stride = args.ckpt_stride
    model = Lyra2(cfg).to(dev)
    model.load_state_dict(c["model"])

    d = Path(args.data_dir)
    tr = MaskedWindows(d / "sft_train.bin", d / "sft_train.mask",
                       args.block_size, args.batch_size, dev)
    va = MaskedWindows(d / "sft_val.bin", d / "sft_val.mask",
                       args.block_size, args.batch_size, dev)
    starts_by_step, n_windows, total_windows, padded = build_schedule(
        tr.n, args.block_size, args.batch_size, args.epochs, args.seed)
    val_starts, _, _, _ = build_schedule(
        va.n, args.block_size, args.batch_size, 1.0, 1234)
    tok_step = args.batch_size * args.block_size
    total = len(starts_by_step)
    start = 0
    opt = Hybrid(model, args.muon_lr, args.adam_lr, fast_fp16=args.fast_fp16)
    best = float("inf")
    prior_secs = 0.0
    if args.resume:
        saved_fast = c.get("fast_fp16")
        if saved_fast is not None and bool(saved_fast) != args.fast_fp16:
            p.error(f"resume checkpoint used fast_fp16={bool(saved_fast)}; pass matching flag")
        saved_tps = c.get("tokens_per_step")
        if saved_tps is not None and saved_tps != tok_step:
            p.error(f"resume checkpoint uses {saved_tps:,} tokens/step; current args use {tok_step:,}")
        saved_windows = c.get("n_windows")
        if saved_windows is not None and saved_windows != n_windows:
            p.error(f"resume checkpoint saw {saved_windows:,} windows; dataset has {n_windows:,}")
        saved_data = c.get("data_tokens")
        if saved_data is not None and saved_data != tr.n:
            p.error(f"resume checkpoint used {saved_data:,} packed tokens; dataset has {tr.n:,}")
        saved_seed = c.get("seed")
        if saved_seed is not None and saved_seed != args.seed:
            p.error(f"resume checkpoint used seed {saved_seed}; pass --seed {saved_seed}")
        if "n_windows" not in c or "tokens_per_step" not in c:
            print("[sft] warning: legacy checkpoint has no schedule metadata; "
                  "the deterministic schedule starts at the saved step", flush=True)
        if "optimizer" in c:
            opt.load_state_dict(c["optimizer"])
        if args.fast_fp16 and c.get("scaler"):
            scaler.load_state_dict(c["scaler"])
        start = int(c.get("step", 0))
        best = float(c.get("best_val", float("inf")))
        prior_secs = float(c.get("train_secs", 0.0))
        print(f"[sft] resumed {src.name} at step {start:,}/{total:,} "
              f"({prior_secs / 3600:.1f}h already trained)", flush=True)
    del c
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if not args.no_compile:
        model.compile_blocks()
    train_amp = torch.autocast("cuda", dtype=dtype, enabled=dev.type == "cuda", cache_enabled=False)
    eval_amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda", cache_enabled=False)

    @torch.no_grad()
    def evaluate():
        model.eval()
        total_loss, supervised = 0.0, 0
        try:
            for starts in val_starts:
                x, y = va.get(starts)
                with eval_amp:
                    h = model(x)
                n_sup = int((y != -100).sum())
                total_loss += chunked_lm_loss(h, model.wte.weight, y, args.loss_chunk).item() * n_sup
                supervised += n_sup
        finally:
            model.train()
        return total_loss / max(supervised, 1)

    tok = Tokenizer(d / "tok.model")

    @torch.no_grad()
    def sample(prompt):
        model.eval()
        try:
            ids = tok.encode(f"<|user|>{prompt}<|assistant|>")
            idx = torch.tensor([ids], dtype=torch.long, device=dev)
            cache = model.init_cache()
            seen = set(ids)
            got = []
            limit = min(64, max(1, cfg.block_size - len(ids)))
            for _ in range(limit):
                with eval_amp:
                    h = model(idx, cache)
                    logits = model.head(h[:, -1, :])[0].float()
                if seen:
                    penalized = torch.tensor(sorted(seen), dtype=torch.long, device=dev)
                    values = logits[penalized]
                    logits[penalized] = torch.where(values > 0, values / 1.15, values * 1.15)
                logits = logits / 0.7
                cutoff = torch.topk(logits, min(40, logits.numel())).values[-1]
                logits = torch.where(logits < cutoff, torch.full_like(logits, float("-inf")), logits)
                nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
                token_id = int(nxt.item())
                if token_id in (tok.eos_token_id, tok.user_token_id, tok.assistant_token_id):
                    break
                got.append(token_id)
                seen.add(token_id)
                idx = nxt.view(1, 1)
            return tok.decode(got)
        finally:
            model.train()

    model.train()
    opt.zero_grad()
    step = start
    t_session = time.perf_counter()

    def elapsed():
        return prior_secs + (time.perf_counter() - t_session)

    saved_step = start if args.resume else -1

    def save():
        nonlocal saved_step
        save_checkpoint({"model": model.state_dict(), "optimizer": opt.state_dict(),
                         "scaler": scaler.state_dict(), "fast_fp16": args.fast_fp16,
                         "step": step, "best_val": best, "cfg": asdict(cfg),
                         "tokens_per_step": tok_step, "data_tokens": tr.n,
                         "n_windows": n_windows, "total_windows": total_windows,
                         "epochs": args.epochs, "seed": args.seed,
                         "train_secs": elapsed()}, out_path)
        saved_step = step

    precision = "FP16" if args.fast_fp16 else "BF16" if dev.type == "cuda" else "FP32"
    print(f"[sft] base {src.name}  {model.num_params() / 1e6:.1f}M  {precision}  "
          f"{tok_step:,} tok/step  (batch {args.batch_size}, block {args.block_size})", flush=True)
    print(f"[sft] {tr.n:,} packed tokens · {n_windows:,} non-overlapping windows · "
          f"{args.epochs:g} epochs = {total_windows:,} windows -> {total:,} steps", flush=True)
    if padded:
        print(f"[sft] final batch repeats {padded} window(s) to fill batch {args.batch_size}", flush=True)
    elif args.epochs >= 1 and float(args.epochs).is_integer():
        print(f"[sft] deterministic shuffle: every packed window is trained exactly "
              f"{int(args.epochs)}×", flush=True)
    elif args.epochs >= 1:
        print("[sft] deterministic shuffle: every full epoch visits every packed window once", flush=True)
    else:
        print("[sft] deterministic shuffle: partial epoch sample", flush=True)

    def read_vram():
        if dev.type != "cuda":
            return 0.0, 0.0, 0.0, 0.0, 0.0
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return ((total_bytes - free_bytes) / 1e9, total_bytes / 1e9,
                torch.cuda.memory_allocated() / 1e9,
                torch.cuda.memory_reserved() / 1e9,
                torch.cuda.max_memory_allocated() / 1e9)

    vram = read_vram()
    dash = SFTDashboard(
        cfg, model.num_params(), src.name, precision, args.batch_size, tok_step,
        n_windows, args.epochs, enabled=sys.stdout.isatty() and not args.no_dashboard,
        title=f"LYRA-2 {out_path.stem.replace('_', ' ').upper()}")
    last_vram = 0.0
    run_loss = 0.0
    run_steps = 0
    ema_speed = 0.0
    val = None
    t_log = time.perf_counter()
    sample_index = 0
    stop = False

    def on_sig(_signum, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_sig)
    try:
        while step < total and not stop:
            frac = min(1.0, (step + 1) / args.warmup) if step < args.warmup else (
                0.1 + 0.45 * (1 + math.cos(math.pi * (step - args.warmup)
                                           / max(1, total - args.warmup))))
            opt.set_lr(args.muon_lr * frac, args.adam_lr * frac)
            x, y = tr.get(starts_by_step[step])
            with train_amp:
                h = model(x)
            if args.fast_fp16:
                # The tied head needs bf16 inputs for fp32 addmm accumulation
                # when cuBLAS is using full fp16 accumulation in the blocks.
                h = h.bfloat16()
            loss = chunked_lm_loss(h, model.wte.weight, y, args.loss_chunk)
            scaler.scale(loss).backward()
            scaler.unscale_(opt.muon)
            scaler.unscale_(opt.adam)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                # Skip both optimizers together. A partially applied step
                # would desynchronize the gates and the matrices.
                opt.zero_grad()
                if (not args.fast_fp16 or scaler.get_scale() <= 1
                        or not torch.isfinite(loss)):
                    raise FloatingPointError(
                        f"Nonfinite gradient at step {step + 1}; resume with BF16")
                scaler.update(new_scale=scaler.get_scale() / 2)
                print(f"[sft] overflow: skipped update, loss scale {scaler.get_scale():g}", flush=True)
                continue
            opt.step()
            scaler.update()
            opt.zero_grad()
            step += 1
            run_loss += loss.item()
            run_steps += 1

            now = time.perf_counter()
            is_eval = step % args.eval_every == 0 or step == total
            is_log = run_steps >= args.log_every or is_eval
            if is_log:
                inst_speed = run_steps * tok_step / max(now - t_log, 1e-6)
                ema_speed = inst_speed if ema_speed == 0 else 0.9 * ema_speed + 0.1 * inst_speed
                dash.hist.append(run_loss / run_steps)
                run_loss, run_steps = 0.0, 0
                t_log = now

            if is_eval:
                val = evaluate()
                prompt = SAMPLE_PROMPTS[sample_index % len(SAMPLE_PROMPTS)]
                sample_text = sample(prompt)
                sample_index += 1
                dash.sample_prompt = prompt
                dash.sample = sample_text
                if val < best:
                    best = val
                save()
                if not dash.enabled:
                    print(f"[sft] val {val:.4f}  best {best:.4f}  saved {out_path}", flush=True)
                    print(f"[sample] Q: {prompt} -> A: {sample_text}", flush=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                t_log = time.perf_counter()

            now = time.perf_counter()
            if now - last_vram >= 5.0:
                vram = read_vram()
                last_vram = now
            session_time = max(now - t_session, 1e-6)
            speed = ema_speed if ema_speed > 0 else (step - start) * tok_step / session_time
            eta = (total - step) * tok_step / max(speed, 1.0)
            shown_loss = run_loss / run_steps if run_steps else (dash.hist[-1] if dash.hist else loss.item())
            done_windows = min(step * args.batch_size, total_windows)
            epoch = done_windows / n_windows
            elapsed_s = elapsed()
            dash.draw(
                step=step, total=total, loss=shown_loss, val=val, best=best,
                lr=args.muon_lr * frac, speed=speed, tokens=step * tok_step,
                total_tokens=total * tok_step, elapsed_s=elapsed_s, eta_s=eta, vram=vram,
                epoch=epoch, epochs=args.epochs, windows=done_windows,
                total_windows=total_windows,
            )
            if is_log and not dash.enabled:
                val_text = f"{val:.4f}" if val is not None else "  -   "
                best_text = f"{best:.4f}" if math.isfinite(best) else "  -   "
                print(f"step {step:,}/{total:,}  loss {shown_loss:.4f}  val {val_text}  "
                      f"best {best_text}  {fmt_speed(speed)} tok/s  "
                      f"epoch {epoch:.2f}/{args.epochs:g}  total {hms(elapsed_s)}  "
                      f"eta {hms(eta)}  vram {vram[0]:.2f}GB", flush=True)
    finally:
        dash.close()

    if stop and step < total:
        if step > saved_step and step > 0:
            save()
            print(f"[sft] interrupted at step {step:,}/{total:,}; saved {out_path}", flush=True)
        else:
            print(f"[sft] interrupted at step {step:,}/{total:,}", flush=True)
        if saved_step >= 0:
            fp16_flag = " --fast-fp16" if args.fast_fp16 else ""
            print(f"[sft] resume with: python sft.py --out {out_path} --resume" + fp16_flag,
                  flush=True)
        return
    print(f"[sft] done, best val {best:.4f}, saved {out_path}")
    print(f"chat with it: python chat.py --ckpt {out_path}")


if __name__ == "__main__":
    main()
