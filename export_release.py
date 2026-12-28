# export_release.py - turn a training checkpoint into an uploadable folder
"""One command produces a complete, self-contained release directory:
weights, config, tokenizer, model.py, chat.py. Nothing imports data.py,
which is what broke the Lyra-1 release.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from model import Lyra2, Lyra2Config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kind", choices=["base", "instruct"], required=True)
    p.add_argument("--tokenizer", default="data/lyra2")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)

    # compile wraps a function here, not the module, but strip defensively
    sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    sd = {k: v.to(dtype).contiguous() for k, v in sd.items()}
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})

    cfg = dict(ck["cfg"])
    cfg.pop("ckpt_stride", None)          # training-only knob
    cfg["model_type"] = "lyra2_span"
    cfg["kind"] = args.kind
    cfg["torch_dtype"] = args.dtype
    cfg["tie_word_embeddings"] = True     # head is wte.T, there is no lm_head
    cfg["training"] = {
        "step": ck.get("step"),
        "best_val": ck.get("best_val"),
        "tokens_per_step": ck.get("tokens_per_step"),
        "train_hours": round(float(ck.get("train_secs", 0)) / 3600, 1),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    tokdir = Path(args.tokenizer)
    for name in ("tok.model", "tok.vocab"):
        shutil.copy(tokdir / name, out / name)
    for name in ("model.py", "chat.py"):
        shutil.copy(Path(name), out / name)

    # prove the exported artifact loads before it is uploaded
    fields = Lyra2Config.__dataclass_fields__
    m = Lyra2(Lyra2Config(**{k: v for k, v in cfg.items() if k in fields}))
    m.load_state_dict(load_file(str(out / "model.safetensors")), strict=True)
    n = sum(t.numel() for t in sd.values())
    size = (out / "model.safetensors").stat().st_size
    print(f"{out}  {n:,} tensors-elements  {size/1e6:.0f} MB  step {cfg['training']['step']}")
    print("verified: state_dict loads strict=True into a fresh model")


if __name__ == "__main__":
    main()
