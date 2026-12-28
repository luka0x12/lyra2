# chat.py - self-contained Lyra-2 client. No data.py, no training deps.
"""Instruct default: <|user|>...<|assistant|> turns with a KV cache.
--base for the pretrained model, which continues text instead of answering.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from model import Lyra2, Lyra2Config

SPECIAL = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<|user|>": 3, "<|assistant|>": 4}
N_SPECIAL = len(SPECIAL)
MARKERS = re.compile(r"(<\|user\|>|<\|assistant\|>)")


class Tokenizer:
    def __init__(self, path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(path))
        self.eos = SPECIAL["<eos>"]
        self.user = SPECIAL["<|user|>"]

    def encode(self, text):
        ids = []
        for piece in MARKERS.split(text):
            if not piece:
                continue
            if piece in SPECIAL:
                ids.append(SPECIAL[piece])
            else:
                ids.extend(i + N_SPECIAL for i in self.sp.Encode(piece, out_type=int))
        return ids

    def decode(self, ids):
        return self.sp.Decode([i - N_SPECIAL for i in ids if i >= N_SPECIAL])


def load(where, device):
    d = Path(where)
    cfg = json.loads((d / "config.json").read_text())
    fields = Lyra2Config.__dataclass_fields__
    model = Lyra2(Lyra2Config(**{k: v for k, v in cfg.items() if k in fields}))
    model.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
    model.to(device).eval()
    return model, Tokenizer(d / "tok.model"), cfg


@torch.no_grad()
def generate(model, tok, ids, cache, args, device):
    """Streams tokens. Cache carries conv states and windowed K/V across calls."""
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    seen = torch.tensor(sorted(set(ids)), dtype=torch.long, device=device)
    got, shown, t0 = [], "", time.perf_counter()
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")
    for _ in range(args.max_new):
        with amp:
            h = model(idx, cache)
            s = model.head(h[:, -1, :])[0].float()
        if args.rep_penalty != 1.0:
            v = s[seen]
            s[seen] = torch.where(v > 0, v / args.rep_penalty, v * args.rep_penalty)
        s = s / max(args.temp, 1e-5)
        if args.top_k:
            kth = torch.topk(s, min(args.top_k, s.numel())).values[-1]
            s = torch.where(s < kth, torch.full_like(s, float("-inf")), s)
        if args.temp <= 0:
            nxt = s.argmax().view(1)
        else:
            nxt = torch.multinomial(F.softmax(s, -1), 1)
        tid = int(nxt.item())
        if tid in (tok.eos, tok.user):
            break
        got.append(tid)
        seen = torch.cat((seen, nxt))
        text = tok.decode(got)
        sys.stdout.write(text[len(shown):])
        sys.stdout.flush()
        shown = text
        idx = nxt.view(1, 1)
    dt = time.perf_counter() - t0
    return shown, len(got), len(got) / max(dt, 1e-6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=".")
    p.add_argument("--base", action="store_true", help="continuation mode, no chat markers")
    p.add_argument("--prompt", default=None, help="one-shot instead of interactive")
    p.add_argument("--max-new", type=int, default=400)
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--rep-penalty", type=float, default=1.15)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, tok, cfg = load(args.model_dir, device)
    limit = cfg["block_size"]
    kind = cfg.get("kind", "instruct")
    print(f"Lyra-2 {kind} · {sum(q.numel() for q in model.parameters())/1e6:.0f}M · "
          f"T={limit} · {device.type}")

    if args.base or kind == "base":
        text = args.prompt or input("prompt> ")
        out, n, rate = generate(model, tok, tok.encode(text), model.init_cache(), args, device)
        print(out)
        print(f"\n[{n} tokens, {rate:.0f} tok/s]")
        return

    print("type a message · /reset clears history · /quit exits\n")
    cache, past = model.init_cache(), 0
    while True:
        try:
            msg = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not msg:
            continue
        if msg in ("/quit", "/exit"):
            break
        if msg == "/reset":
            cache, past = model.init_cache(), 0
            print("[history cleared]\n")
            continue
        if msg == "/help":
            print("/reset clears history · /quit exits · context is "
                  f"{limit} tokens\n")
            continue

        new = tok.encode(f"<|user|>{msg}<|assistant|>")
        if past + len(new) + args.max_new > limit:
            print("[context full, history cleared]")
            cache, past = model.init_cache(), 0
        sys.stdout.write("lyra> ")
        out, n, rate = generate(model, tok, new, cache, args, device)
        past = cache["offset"]
        print(f"\n[{rate:.0f} tok/s · context {past}/{limit}]\n")


if __name__ == "__main__":
    main()
