# Lyra-2 SPAN

Lyra-2 is a **453M-parameter** decoder-only language model with an 8192-token
context, English and Serbian pretraining data, and an instruction-tuning stage.
The default has 452,951,856 trainable parameters: 24 layers, width 1280,
SwiGLU width 3584 and a tied 32768-token vocabulary.

![Lyra](lyra.svg)

## Setup

Run from the project directory. Tested on Linux with Python 3.14, PyTorch
2.15.0+cu132 and an RTX 3060 Ti (8 GB). For a new environment with a
compatible NVIDIA driver:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install numpy==2.5.4 sentencepiece==0.2.3 pyarrow==26.0.1 huggingface_hub==2.4.0
```

Training reads `data/lyra2/{meta.json,tok.model,train_ids.bin,val_ids.bin}`.
The local corpus already contains 11,229,361,917 training tokens and 55,400,548
validation tokens. Use `python data.py --out data/lyra2` only to build a new
corpus in an empty directory. Keep the tokenizer paired with its token files.

## Train on one RTX 3060 Ti

```bash
# Compare the default and experimental paths. Neither writes checkpoints.
python train.py --resume --benchmark 8
python train.py --resume --fast-fp16 --benchmark 8

# Continue the 453M run in checkpoints/lyra2_453m with the default BF16 path.
python train.py --resume

# For a fresh run, choose an unused directory.
python train.py --ckpt-dir checkpoints/lyra2_453m_new
```

Omit `--resume` from the benchmark for random initialization. `--ckpt-dir`
selects a different run. A fresh run refuses to overwrite `last.pt` or
`best.pt`. Use the same directory for resume, SFT and chat. Resume prefers
`last.pt` and checks the architecture. Ctrl+C finishes the current update
before saving. A failed update leaves the
previous checkpoint in place. Reserve space for the temporary file as well
as the last and best checkpoints (about 2.72 GB each).

The default microbatch is one 8192-token sequence. Four backward passes
accumulate 32,768 tokens per optimizer update. `--benchmark` measures real
training windows, forward, backward, gradient clipping and both optimizers.
It excludes warmup, evaluation, generation and checkpoint writes. The days
estimate assumes continuous training at the measured rate. Windows are
sampled with replacement, so a corpus equivalent describes token count.

The benchmark fixes the training windows, runs two warmup updates and
reports BF16 validation loss after timing. Use the same checkpoint and the
same number of updates when comparing runs.

Measured on the stock RTX 3060 Ti, starting from the same step-21 checkpoint.
Both runs used 262,144 timed tokens (8 updates) and the same 65,536 validation
tokens after update 10. Peak allocation excludes CUDA overhead and desktop use.

| Training mode | Tokens/s | Peak PyTorch allocation (GiB) | Validation loss | Estimated days for 11.23B tokens |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 6,369 | 6.19 | 9.898171 | 20.41 |
| `--fast-fp16` | 8,846 | 6.19 | 9.897993 | 14.69 |

This short comparison checks for an immediate loss regression. It cannot
establish final answer quality or long-run stability. In a separate three-update
timing run, `--fast-fp16 --full-recompute` used 5.48 GiB at 7,863 tokens/s.

`python train.py --resume --fast-fp16` opts into cuBLASLt with FP16 block
accumulation and dynamic loss scaling. The vocabulary head uses BF16 inputs
and fp32 weight-gradient accumulation. Both optimizers skip a step together
on gradient overflow. The scaler is checkpointed. Omit `--fast-fp16` to
return to BF16. Lower precision can alter convergence, so compare validation
loss over the training run before committing to the faster path.

## Architecture

Three receptive-field widths in one stack (`model.py`):

- **Conv stem**: six causal depthwise convolutions (kernel 4), each followed
  by a pointwise projection.
- **Windowed attention**: GQA (2 KV heads), RoPE, QK-norm and a 512-token
  window on three of every four attention layers. Native CUDA FlashAttention
  uses a left radius of 511 plus the current token. Each layer has 10 query
  heads of width 128.
- **Global attention**: every fourth attention layer sees the full context.
- SwiGLU MLPs, RMSNorm, learned residual gates initialised at 1/sqrt(L).
- The vocabulary head processes 1024 tokens at a time. It computes each
  chunk's derivatives while the logits are live and adds the weight gradient
  into one fp32 buffer. The loss reduction runs in fp32.

Generation (`chat.py`) is KV-cached: conv layers carry their last 3 inputs,
windowed attention keeps 512 keys, global attention keeps the whole context.

## Training memory

The old whole-model backward ran out of memory with batch 1 after the first
optimizer update. Each block now compiles and returns gradients independently,
so PyTorch can accumulate them before the next block finishes. Selective
checkpointing keeps attention and MLP down-projection outputs during backward.
If desktop applications leave too little VRAM, add `--full-recompute` to
trade throughput for memory while keeping the same model and sequence length.

Muon (Jordan 2024) updates every 2-D matrix, including the tied embedding.
On CUDA, 452,853,760 momentum entries use bf16, saving 905,707,520 bytes
compared with fp32. Model weights and accumulated parameter gradients stay
fp32. Older fp32 momentum is converted when loading. AdamW updates norm
gains, gates and convolution kernels. In fast mode Muon normalizes in fp32
before FP16 Newton-Schulz iterations on block matrices. The 32768-row tied
embedding keeps the original BF16 update path.

## Schedule

The [MiniCPM WSD schedule](https://arxiv.org/abs/2404.06395) here uses up
to 2000 warmup steps, a constant LR, then cosine cooldown over the last 20%.
`--max-steps` changes the schedule. Use `--benchmark` for timing instead.

## Instruction tuning and chat

```
# After pretraining
python serbian_sft.py               # 20,000 clean Serbian rows -> data/SFT/serbian_core.jsonl
python data_sft.py --local-only     # rebuild all.jsonl from local caches (no network)
python sft_data.py                  # pack the balanced train/val token streams
python sft.py

# talk to it
python chat.py --ckpt checkpoints/lyra2_453m/sft.pt
python chat.py --ckpt checkpoints/lyra2_453m/sft.pt --prompt "What is the capital of France?"

# correctness checks (seconds)
python test_lyra.py
```

`sft.py` draws an SFT dashboard when stdout is a TTY (use `--no-dashboard` to
force plain logs). It shuffles the packed windows deterministically per epoch
and covers every window once per epoch: at the current 7.34M-token corpus,
2 epochs at batch 4 x 2048 tokens is exactly 1,791 steps. Each evaluation saves
`sft.pt` and generates a short sample in English or Serbian.

REPL commands: `/reset` clears history, `/quit` exits. Sampling defaults:
temp 0.7, top-k 40, repetition penalty 1.15; flags on `chat.py`.

## SFT mixture

`serbian_sft.py` generates `data/SFT/serbian_core.jsonl`: 20,000 deterministic
Serbian rows in Latin script with proper diacritics (č, ć, đ, š, ž). It covers
conversation, geography and capitals, definitions, translations, science,
Serbia, calendar, spelling and arithmetic; there is no machine translation or
raw web dump.

`data_sft.py` downloads and curates external English and Serbian sources into
`data/SFT/` as normalized JSONL with `all.jsonl` and `manifest.json`. Use
`python data_sft.py --local-only` to rebuild `curated_core.jsonl`,
`serbian_core.jsonl`, `world_knowledge.jsonl` and `all.jsonl` offline from the
cached files. The default training mix excludes `tulu3` (non-commercial
subsets), `openhermes` (no stated license), `triviaqa` (license unclear),
`aya_sr` (mixed quality), and `world_knowledge` (kept for reference, but its
~155-word markdown answers are too verbose for simple QA). English training
rows come from smol-smoltalk, smoltalk, ultrachat, dolly, oasst2, nq_open and
the hand-written `data/lyra2/SFT/*.jsonl` style files.

`sft_data.py` packs the local mix with no network access. It holds out val
from unique rows before any repetition, then balances supervised tokens
(answer + EOS, prompts masked) to 20% Serbian / 80% English. Serbian rows are
short (~16 supervised tokens), so they are repeated about 3.1x while English
is subsampled without replacement. Default output is 5M supervised tokens
(~7.3M packed tokens), 600 val conversations (300 sr / 300 en), and
`data/lyra2/sft_report.json` with exact per-language and per-source counts.
Tune with `--serbian-frac`, `--total-supervised-tokens`, `--val-sr` and
`--val-en`.

## Known limits

The desktop and other processes share GPU memory. Run only one training
process at a time. Short training runs check memory and speed. Answer quality
and retrieval across an 8192-token prompt require evaluation after training.
