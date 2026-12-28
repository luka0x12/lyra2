# data.py - Lyra-2 corpus pipeline
"""fetch -> pack -> tok -> encode.

Fetch uses hf_hub_download plus pyarrow directly. No datasets import anywhere in
that path, because its builder-config resolution is a second failure surface we
do not need.

Two rules learned the hard way:
  - log traceback.format_exc(), never just the exception class name
  - never hardcode a column name; read it from the parquet schema
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from collections import deque
from pathlib import Path

import numpy as np

SPECIAL = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "<|user|>": 3, "<|assistant|>": 4}
N_SPECIAL = len(SPECIAL)
MARKERS = re.compile(r"(<\|user\|>|<\|assistant\|>)")
CHUNK = 4_000_000

RESET = "\033[0m"; BOLD = "\033[1m"
def fg(n): return f"\033[38;5;{n}m"

ORANGE, INK, DIM, FAINT = 208, 252, 244, 240
GREEN, YELLOW, RED, PANEL = 77, 214, 196, 238
ANSI = re.compile(r"\033\[[0-9;]*m")
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
BLOCKS = "▁▂▃▄▅▆▇█"
STAGES = ["fetch", "pack", "tok", "encode"]

RETRY_HINTS = ("HTTP", "Connection", "Timeout", "Protocol", "Chunked", "SSL")
COLUMN_CANDIDATES = ("text", "content", "raw_content", "document", "body", "code")

CYR2LAT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ђ": "đ", "е": "e",
    "ж": "ž", "з": "z", "и": "i", "ј": "j", "к": "k", "л": "l", "љ": "lj",
    "м": "m", "н": "n", "њ": "nj", "о": "o", "п": "p", "р": "r", "с": "s",
    "т": "t", "ћ": "ć", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "č",
    "џ": "dž", "ш": "š",
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Ђ": "Đ", "Е": "E",
    "Ж": "Ž", "З": "Z", "И": "I", "Ј": "J", "К": "K", "Л": "L", "Љ": "Lj",
    "М": "M", "Н": "N", "Њ": "Nj", "О": "O", "П": "P", "Р": "R", "С": "S",
    "Т": "T", "Ћ": "Ć", "У": "U", "Ф": "F", "Х": "H", "Ц": "C", "Ч": "Č",
    "Џ": "Dž", "Ш": "Š",
})

SOURCES = [
    dict(name="fineweb_edu", repo="HuggingFaceFW/fineweb-edu",
         configs=["sample-100BT", "sample-10BT"], lang="en", budget=7.8e9, cpt=4.0),
    dict(name="fineweb", repo="HuggingFaceFW/fineweb",
         configs=["sample-100BT", "sample-10BT"], lang="en", budget=1.8e9, cpt=4.0),
    dict(name="cosmopedia", repo="HuggingFaceTB/smollm-corpus",
         configs=["cosmopedia-v2"], lang="en", budget=1.2e9, cpt=4.0),
    dict(name="python_edu", repo="HuggingFaceTB/smollm-corpus",
         configs=["python-edu", "python_edu"], lang="en", budget=0.72e9, cpt=3.4),
    dict(name="finemath", repo="HuggingFaceTB/finemath",
         configs=["finemath-4plus", "finemath-3plus"], lang="en", budget=0.48e9, cpt=3.8),
    dict(name="fineweb2_sr_latn", repo="HuggingFaceFW/fineweb-2",
         configs=["srp_Latn"], lang="sr", budget=1.4e9, cpt=2.6),
    dict(name="fineweb2_sr_cyrl", repo="HuggingFaceFW/fineweb-2",
         configs=["srp_Cyrl"], lang="sr", budget=0.6e9, cpt=2.6, optional=True),
]


def mem_free_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return 999.0


def hold_for_memory(floor_gb, dash, label):
    for _ in range(150):
        if mem_free_gb() >= floor_gb:
            return True
        dash.note = f"{label}: waiting, {mem_free_gb():.1f}GB free"
        time.sleep(0.5)
    dash.error(f"{label}: MemAvailable stayed under {floor_gb}GB")
    return False


def vislen(s): return len(ANSI.sub("", s))


def fit(s, w):
    n = vislen(s)
    if n <= w:
        return s + " " * (w - n)
    return ANSI.sub("", s)[:max(0, w - 1)] + "…"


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
    return fg(ORANGE) + "".join(BLOCKS[max(0, min(7, int((v - lo) / rng * 7)))] for v in vals) + RESET


def hms(s):
    s = max(0, int(s))
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


def human(n):
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f}{unit}"
    return f"{n:.0f}"


def dir_bytes(p):
    total = 0
    for f in Path(p).rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


class _Quiet:
    """tqdm and SentencePiece write to fd 2 from C. Redirect it so the alt
    screen stays intact; the text still lands in errors.log."""
    def __init__(self, fh):
        self.fh = fh
        self.saved = None

    def __enter__(self):
        sys.stderr.flush()
        self.saved = os.dup(2)
        os.dup2(self.fh.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stderr.flush()
        os.dup2(self.saved, 2)
        os.close(self.saved)
        return False


class Dashboard:
    def __init__(self, out, enabled=True):
        self.out = Path(out)
        self.enabled = enabled
        self.W = max(64, min(shutil.get_terminal_size().columns - 2, 84))
        self.stage = "init"
        self.src = {}
        self.enc = {"tokens": 0, "target": 0, "docs": 0}
        self.body = []
        self.hist = deque(maxlen=48)
        self.logs = deque(maxlen=6)
        self.frame = 0
        self.t0 = time.time()
        self.unit = "chars"
        self.ema = 0.0
        self.mem = mem_free_gb()
        self.note = ""
        self._rt = time.time()
        self._rv = 0
        self._disk_t = 0.0
        self._disk = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.errfh = open(self.out / "errors.log", "a", buffering=1, encoding="utf-8")
        if enabled:
            sys.stdout.write("\033[?1049h\033[2J\033[?25l"); sys.stdout.flush()
        threading.Thread(target=self._tick, daemon=True).start()

    def quiet(self):
        return _Quiet(self.errfh)

    def _tick(self):
        while not self._stop.wait(0.4):
            self.draw()

    def set_stage(self, name):
        self.stage = name
        self.unit = "tok" if name == "encode" else "chars"
        self.hist.clear()
        self.ema = 0.0
        self._rv = 0
        self._rt = time.time()
        self.log(f"stage {name} started")

    def log(self, msg):
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"{fg(FAINT)}{stamp}{RESET} {fg(DIM)}{msg}{RESET}")
        if not self.enabled:
            print(f"[{self.stage}] {msg}", flush=True)

    def error(self, msg):
        self.errfh.write(f"{time.strftime('%F %T')} [{self.stage}] {msg}\n")
        self.log(f"ERROR {msg}")

    def trace(self, label):
        tb = traceback.format_exc()
        self.errfh.write(f"{time.strftime('%F %T')} [{self.stage}] {label}\n{tb}\n")
        self.errfh.flush()
        last = [l for l in tb.strip().splitlines() if l.strip()][-1]
        self.log(last[:110])

    def rate_reset(self, v):
        self._rv = v
        self._rt = time.time()

    def progress(self, cumulative):
        now = time.time()
        if now - self._rt >= 1.0:
            inst = (cumulative - self._rv) / (now - self._rt)
            self.ema = inst if self.ema == 0 else 0.85 * self.ema + 0.15 * inst
            self.hist.append(self.ema)
            self._rv = cumulative
            self._rt = now

    def panel(self, title, rows):
        W = self.W
        out = [fg(PANEL) + "╭" + fg(ORANGE) + BOLD + f"─ {title} " + RESET
               + fg(PANEL) + "─" * max(0, W - 5 - len(title)) + "╮" + RESET]
        for r in rows:
            out.append(fg(PANEL) + "│" + RESET + fit(r, W - 2) + fg(PANEL) + "│" + RESET)
        out.append(fg(PANEL) + "╰" + "─" * (W - 2) + "╯" + RESET)
        return out

    def draw(self):
        if not self.enabled:
            return
        with self._lock:
            self.frame += 1
            W = self.W
            now = time.time()
            if now - self._disk_t >= 5.0:
                self._disk = dir_bytes(self.out)
                self._disk_t = now
            self.mem = mem_free_gb()
            spin = fg(ORANGE) + SPIN[self.frame % len(SPIN)] + RESET
            idx = STAGES.index(self.stage) + 1 if self.stage in STAGES else 0
            trail = " ".join(
                (fg(ORANGE) + s + RESET if s == self.stage else
                 fg(GREEN) + s + RESET if STAGES.index(s) < idx - 1 else fg(FAINT) + s + RESET)
                for s in STAGES)
            mc = GREEN if self.mem > 4 else (YELLOW if self.mem > 2 else RED)
            rows = self.panel("LYRA-2 CORPUS", [
                f"{spin} {trail}  {fg(DIM)}elapsed{RESET} {fg(INK)}{hms(now - self.t0)}{RESET}"
                f"  {fg(DIM)}disk{RESET} {fg(INK)}{self._disk / 1e9:.1f}GB{RESET}"
                f"  {fg(DIM)}ram free{RESET} {fg(mc)}{self.mem:.1f}GB{RESET}"])
            if self.stage == "fetch" and self.src:
                body = []
                for name, s in self.src.items():
                    frac = s["chars"] / s["target"] if s["target"] else 0
                    st = s["state"]
                    col = {"done": GREEN, "live": ORANGE,
                           "fail": RED, "skip": FAINT}.get(st, DIM)
                    shard = f"{s['file_idx']}/{s['files']}" if s["files"] else "-"
                    body.append(
                        f"{fg(col)}{name:<18}{RESET} {fg(col)}{bar(frac, W - 54)}{RESET} "
                        f"{fg(INK)}{frac * 100:5.1f}%{RESET} "
                        f"{fg(DIM)}{human(s['chars'])}{RESET} {fg(FAINT)}{shard} {st}{RESET}")
                rows += self.panel(" SOURCES ", body)
            elif self.stage == "encode":
                e = self.enc
                frac = e["tokens"] / e["target"] if e["target"] else 0
                rows += self.panel(" ENCODE ", [
                    f"{fg(ORANGE)}{bar(frac, W - 14)}{RESET} {fg(INK)}{frac * 100:5.1f}%{RESET}",
                    f"{fg(DIM)}tokens{RESET} {fg(INK)}{e['tokens'] / 1e9:.3f}B"
                    f"/{e['target'] / 1e9:.2f}B{RESET}  "
                    f"{fg(DIM)}docs{RESET} {fg(INK)}{e['docs']:,}{RESET}"])
            elif self.body:
                rows += self.panel(f" {self.stage.upper()} ", self.body)
            rows += self.panel(" RATE ", [
                f"{fg(ORANGE)}{BOLD}{human(self.ema)}{RESET} {fg(DIM)}{self.unit}/s{RESET}   "
                + spark(self.hist, W - 30)])
            if self.note:
                rows += self.panel(" NOTE ", [fg(YELLOW) + self.note + RESET])
            if self.logs:
                rows += self.panel(" LOG ", list(self.logs))
            sys.stdout.write("\033[H" + "\n".join(rows) + "\n"); sys.stdout.flush()

    def close(self):
        self._stop.set()
        if self.enabled:
            sys.stdout.write("\033[?25h\033[?1049l"); sys.stdout.flush()
        self.errfh.close()


class Tokenizer:
    def __init__(self, path):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(path))
        self.vocab_size = len(self.sp) + N_SPECIAL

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

    @property
    def eos_token_id(self):
        return SPECIAL["<eos>"]

    @property
    def user_token_id(self):
        return SPECIAL["<|user|>"]

    @property
    def assistant_token_id(self):
        return SPECIAL["<|assistant|>"]


def normalize(text, translit):
    t = unicodedata.normalize("NFKC", str(text or ""))
    if translit:
        t = t.translate(CYR2LAT)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def path_hit(f, pattern):
    return f.startswith(pattern + "/") or ("/" + pattern + "/") in f


def list_shards(out, repo, configs, dash):
    from huggingface_hub import HfApi
    cache = out / "manifests" / (repo.replace("/", "__") + ".json")
    if cache.exists():
        files = json.loads(cache.read_text())
    else:
        if dash:
            dash.log(f"listing {repo}")
            with dash.quiet():
                files = list(HfApi().list_repo_files(repo, repo_type="dataset"))
        else:
            files = list(HfApi().list_repo_files(repo, repo_type="dataset"))
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(files))
    for cfg in configs:
        got = sorted(f for f in files
                     if f.endswith(".parquet") and path_hit(f, cfg))
        if got:
            return got, cfg
    return [], None


def choose_column(pf):
    """A named text column wins. Otherwise a string column only qualifies if its
    contents are document-length: smollm-corpus python-edu carries blob_id, path
    and repo_name, and picking the longest of those would train on file paths."""
    import pyarrow as pa
    names = pf.schema_arrow.names
    for want in COLUMN_CANDIDATES:
        if want in names:
            return want
    try:
        b = next(pf.iter_batches(batch_size=8))
    except StopIteration:
        raise KeyError(f"empty shard, schema={names}")
    best, best_avg = None, 0.0
    for i, field in enumerate(pf.schema_arrow):
        if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
            continue
        vals = [v for v in b.column(i).to_pylist() if isinstance(v, str)]
        if not vals:
            continue
        avg = sum(len(v) for v in vals) / len(vals)
        if avg > best_avg:
            best, best_avg = field.name, avg
    if best is None or best_avg < 200:
        raise KeyError(f"metadata-only shard, no text column; schema={names}, "
                       f"longest string avg={best_avg:.0f} chars")
    return best


def shard_rows(repo, filename, cache_dir, batch, dash=None):
    """Download, open, iterate. The parquet stays in cache_dir until the shard
    is fully consumed, so a killed run reopens it instead of downloading it
    again; an interrupted download resumes from the .incomplete file."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if dash:
        with dash.quiet():
            local = hf_hub_download(repo_id=repo, filename=filename,
                                    repo_type="dataset", local_dir=str(cache_dir))
    else:
        local = hf_hub_download(repo_id=repo, filename=filename,
                                repo_type="dataset", local_dir=str(cache_dir))
    pf = pq.ParquetFile(local)
    col = choose_column(pf)
    if dash:
        dash.log(f"{Path(filename).name}: column '{col}', {pf.metadata.num_rows:,} rows")
    for b in pf.iter_batches(batch_size=batch, columns=[col]):
        for v in b.column(0).to_pylist():
            if isinstance(v, str):
                yield v


def retryable(exc):
    return any(h in type(exc).__name__ for h in RETRY_HINTS)


def load_state(out, name):
    p = out / "state" / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"file_idx": 0, "row": 0, "docs": 0, "chars": 0, "done": False}


def save_state(out, name, st):
    p = out / "state" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st))
    tmp.replace(p)


def recover(out, dash):
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (out / "state").mkdir(parents=True, exist_ok=True)
    kept = 0
    for s in SOURCES:
        name = s["name"]
        target = s["budget"] * s["cpt"]
        st = load_state(out, name)
        f = raw / f"{name}.jsonl"
        size = f.stat().st_size if f.exists() else 0
        if st["done"]:
            kept += st["chars"]
            continue
        if st["chars"] > 0 and size == 0:
            # state outlived its data; re-fetching is the only option
            save_state(out, name, {"file_idx": 0, "row": 0, "docs": 0,
                                   "chars": 0, "done": False})
            dash.log(f"{name}: raw file missing, restarting")
            continue
        if size > 0 and st["chars"] == 0:
            # data on disk that the state never indexed; keep it aside
            f.rename(f.with_suffix(".jsonl.partial"))
            save_state(out, name, {"file_idx": 0, "row": 0, "docs": 0,
                                   "chars": 0, "done": False})
            dash.log(f"{name}: {size / 1e9:.2f}GB with no state, set aside")
            continue
        if size >= target:
            st.update(chars=int(target), done=True, file_idx=0, row=0)
            save_state(out, name, st)
            kept += int(target)
            dash.log(f"{name}: recovered {size / 1e9:.2f}GB, done")
    if kept:
        dash.note = f"recovered {kept / 1e9:.1f}B chars from disk"


def probe(args):
    """No dashboard, no alt screen, full output. This is the command that ends
    the guessing when a source fails."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets = [s for s in SOURCES if not args.sources or s["name"] in args.sources]
    if not targets:
        raise SystemExit(f"no source named {args.sources}")
    cache = out / "shards"
    cache.mkdir(parents=True, exist_ok=True)
    for s in targets:
        print(f"\n=== {s['name']} ({s['repo']}) ===", flush=True)
        shards, cfg = list_shards(out, s["repo"], s["configs"], None)
        print(f"config matched: {cfg}   shards: {len(shards)}")
        if not shards:
            print("NO SHARDS. available parquet prefixes:")
            files = json.loads((out / "manifests" /
                                (s["repo"].replace("/", "__") + ".json")).read_text())
            pre = sorted({"/".join(f.split("/")[:2]) for f in files
                          if f.endswith(".parquet")})
            for p in pre[:30]:
                print("  ", p)
            continue
        print("first shard:", shards[0])
        try:
            n = 0
            for text in shard_rows(s["repo"], shards[0], cache, 8):
                if n == 0:
                    print("first row:", repr(text[:220]))
                n += 1
                if n >= 3:
                    break
            print(f"OK: read {n} rows from {s['name']}")
        except Exception:
            traceback.print_exc()


def stage_fetch(args, out, dash):
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cache = out / "shards"
    cache.mkdir(parents=True, exist_ok=True)
    recover(out, dash)

    chosen = [s for s in SOURCES if not args.sources or s["name"] in args.sources]
    for s in chosen:
        st = load_state(out, s["name"])
        dash.src[s["name"]] = dict(chars=st["chars"], target=s["budget"] * s["cpt"],
                                   state="done" if st["done"] else "wait",
                                   file_idx=st["file_idx"], files=0)
    dash.draw()

    for s in chosen:
        name = s["name"]
        slot = dash.src[name]
        st = load_state(out, name)
        if st["done"] and not args.force:
            slot["state"] = "done"
            continue
        try:
            shards, cfg = list_shards(out, s["repo"], s["configs"], dash)
        except Exception as exc:
            dash.error(f"{name} listing: {type(exc).__name__}: {exc}")
            dash.trace(f"{name} listing")
            slot["state"] = "fail"
            continue
        if not shards:
            slot["state"] = "skip" if s.get("optional") else "fail"
            dash.log(f"{name}: no shards for {s['configs']}; run --probe {name}")
            continue

        slot["files"] = len(shards)
        slot["state"] = "live"
        dash.rate_reset(st["chars"])
        dash.log(f"{name}: {len(shards)} shards via {cfg}")
        if st["file_idx"] >= len(shards) and st["chars"] == 0:
            # a past run advanced the index without writing a single char
            st.update(file_idx=0, row=0)
            save_state(out, name, st)
            dash.log(f"{name}: empty state past the last shard, retrying")
        fh = open(raw / f"{name}.jsonl", "a", encoding="utf-8")
        pending = 0
        fatal = False
        failed_any = False
        try:
            for fi in range(st["file_idx"], len(shards)):
                if st["chars"] >= slot["target"] or fatal:
                    break
                st["file_idx"] = fi
                slot["file_idx"] = fi
                dash.log(f"{name}: shard {fi + 1}/{len(shards)} {Path(shards[fi]).name}")
                rows = None
                for attempt in range(3):
                    if not hold_for_memory(args.min_free_gb, dash, name):
                        raise MemoryError(f"{name}: low memory")
                    try:
                        rows = shard_rows(s["repo"], shards[fi], cache,
                                          args.arrow_batch, dash)
                        first = next(rows, None)
                        break
                    except Exception as exc:
                        dash.error(f"{name} shard {fi} attempt {attempt + 1}: "
                                   f"{type(exc).__name__}: {exc}")
                        dash.trace(f"{name} shard {fi}")
                        rows = None
                        if not retryable(exc):
                            # a schema or code fault will not fix itself on retry
                            fatal = True
                            break
                        time.sleep(2.0 * (attempt + 1))
                if rows is None:
                    if fatal:
                        break
                    failed_any = True
                    st["row"] = 0
                    st["file_idx"] = fi + 1
                    save_state(out, name, st)
                    continue

                skip = st["row"]
                ri = 0
                if first is not None:
                    if skip == 0:
                        text = normalize(first, args.transliterate)
                        if len(text) >= args.min_chars:
                            fh.write(json.dumps({"text": text, "lang": s["lang"]},
                                                ensure_ascii=False) + "\n")
                            st["docs"] += 1
                            st["chars"] += len(text)
                            slot["chars"] = st["chars"]
                            pending += 1
                            dash.progress(st["chars"])
                    ri = 1
                for raw_text in rows:
                    cur = ri
                    ri += 1
                    if cur < skip:
                        continue
                    text = normalize(raw_text, args.transliterate)
                    st["row"] = cur + 1
                    if len(text) < args.min_chars:
                        continue
                    fh.write(json.dumps({"text": text, "lang": s["lang"]},
                                        ensure_ascii=False) + "\n")
                    st["docs"] += 1
                    st["chars"] += len(text)
                    slot["chars"] = st["chars"]
                    pending += 1
                    dash.progress(st["chars"])
                    if pending >= 2000:
                        fh.flush()
                        save_state(out, name, st)
                        pending = 0
                        if not hold_for_memory(args.min_free_gb, dash, name):
                            raise MemoryError(f"{name}: low memory")
                    if st["chars"] >= slot["target"]:
                        break
                fh.flush()
                st["row"] = 0
                st["file_idx"] = fi + 1
                save_state(out, name, st)
                try:
                    os.unlink(cache / shards[fi])
                except OSError:
                    pass
            slot["file_idx"] = st["file_idx"]
            exhausted = st["file_idx"] >= len(shards) and not failed_any
            st["done"] = st["chars"] >= slot["target"] or exhausted
            slot["state"] = "done" if st["done"] else "fail"
            if st["done"] and st["chars"] < slot["target"]:
                dash.note = (f"{name}: all {len(shards)} shards read, "
                             f"{human(st['chars'])}/{human(slot['target'])} chars")
            elif not st["done"]:
                dash.note = (f"{name} stopped at {human(st['chars'])}"
                             f"/{human(slot['target'])} chars; see errors.log")
        except MemoryError as exc:
            dash.error(str(exc))
            slot["state"] = "fail"
            raise
        except KeyboardInterrupt:
            dash.log(f"{name} interrupted, state saved")
            raise
        finally:
            fh.flush(); fh.close()
            save_state(out, name, st)


def python_pack(shards, dest, min_chars, dash):
    import hashlib
    seen = set()
    kept = 0
    with open(dest, "w", encoding="utf-8") as w:
        for path in shards:
            for line in open(path, encoding="utf-8"):
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                t = row.get("text", "")
                if len(t) < min_chars:
                    continue
                key = hashlib.blake2b(" ".join(t.lower().split()).encode(),
                                      digest_size=8).digest()
                if key in seen:
                    continue
                seen.add(key)
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                dash.progress(kept)
    dash.log(f"python pack kept {kept:,}")


def stage_pack(args, out, dash):
    shards = sorted(str(p) for p in (out / "raw").glob("*.jsonl"))
    if not shards:
        raise SystemExit("no raw shards")
    dest = out / "packed.jsonl"
    manifest = Path("rust/pack/Cargo.toml")
    binary = Path("rust/pack/target/release/lyra-pack")
    dash.body = [f"{fg(DIM)}shards{RESET} {fg(INK)}{len(shards)}{RESET}"]
    if manifest.exists() and shutil.which("cargo") and not args.no_rust:
        if not binary.exists() or args.rebuild:
            dash.log("building rust packer")
            with dash.quiet():
                r = subprocess.run(["cargo", "build", "--release",
                                    "--manifest-path", str(manifest)],
                                   capture_output=True, text=True)
            if r.returncode:
                dash.error(f"cargo build failed: {r.stderr[-400:]}")
                python_pack(shards, dest, args.min_chars, dash)
                return
        dash.log("rust packer running")
        p = subprocess.Popen([str(binary), "--out", str(dest),
                              "--min-chars", str(args.min_chars),
                              "--seed", str(args.seed),
                              "--min-free-mb", str(int(args.min_free_gb * 1024)),
                              "--inputs"] + shards,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            line = line.rstrip()
            if line:
                dash.body = [fg(DIM) + line + RESET]
                dash.log(line)
            if not hold_for_memory(args.min_free_gb, dash, "pack"):
                p.terminate()
                raise MemoryError("pack: low memory")
        p.wait()
        if p.returncode:
            raise SystemExit(f"packer exited {p.returncode}")
    else:
        python_pack(shards, dest, args.min_chars, dash)


def stage_tok(args, out, dash):
    import sentencepiece as spm
    rng = random.Random(args.seed)
    got = {"en": 0, "sr": 0}
    hold = {"en": deque(maxlen=200), "sr": deque(maxlen=200)}
    want = args.tok_sample_chars // 2
    sample = out / "tok_sample.txt"
    with open(sample, "w", encoding="utf-8") as f:
        for path in sorted((out / "raw").glob("*.jsonl")):
            if all(got[k] >= want for k in got):
                break
            for line in open(path, encoding="utf-8"):
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                lang = row.get("lang", "en")
                if lang not in got or got[lang] >= want:
                    continue
                if rng.random() >= 0.02:
                    continue
                t = row["text"][:4000]
                f.write(t.replace("\n", " ") + "\n")
                got[lang] += len(t)
                hold[lang].append(t)
                dash.progress(got["en"] + got["sr"])
    for lang in ("en", "sr"):
        dash.log(f"sample {lang}: {got[lang] / 1e6:.1f}M chars")
        if got[lang] < want * 0.5:
            dash.note = f"{lang} sample thin, coverage may suffer"
    dash.body = [f"{fg(DIM)}vocab{RESET} {fg(INK)}{args.vocab_size:,}{RESET}",
                 fg(ORANGE) + "training SentencePiece" + RESET]
    t0 = time.time()
    with dash.quiet():
        spm.SentencePieceTrainer.train(
            input=str(sample), model_prefix=str(out / "tok"),
            vocab_size=args.vocab_size - N_SPECIAL, model_type="bpe",
            byte_fallback=True, character_coverage=0.9995,
            max_sentencepiece_length=16, split_digits=True,
            num_threads=max(1, (os.cpu_count() or 4) // 2),
            input_sentence_size=1_000_000, shuffle_input_sentence=True,
            unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1)
    dash.log(f"tokenizer trained in {time.time() - t0:.0f}s")
    tok = Tokenizer(out / "tok.model")
    report = {"vocab_size": tok.vocab_size, "langs": {}}
    body = []
    for lang in ("en", "sr"):
        docs = list(hold[lang])
        if not docs:
            dash.error(f"no {lang} sample, cannot measure coverage")
            continue
        words = sum(len(t.split()) for t in docs)
        chars = sum(len(t) for t in docs)
        toks = sum(len(tok.encode(t)) for t in docs)
        tpw = toks / max(words, 1)
        cpt = chars / max(toks, 1)
        assumed = next(s["cpt"] for s in SOURCES if s["lang"] == lang)
        report["langs"][lang] = dict(tokens_per_word=tpw, chars_per_token=cpt,
                                     assumed_cpt=assumed)
        body.append(f"{fg(DIM)}{lang}{RESET} {fg(INK)}{tpw:.3f}{RESET} tok/word  "
                    f"{fg(INK)}{cpt:.2f}{RESET} chars/tok  "
                    f"{fg(FAINT)}assumed {assumed:.2f}{RESET}")
        dash.log(f"{lang}: {tpw:.3f} tok/word, {cpt:.2f} chars/tok")
        if cpt < assumed * 0.85:
            need = sum(s["budget"] for s in SOURCES if s["lang"] == lang) * cpt
            have = sum(load_state(out, s["name"])["chars"]
                       for s in SOURCES if s["lang"] == lang)
            dash.note = f"{lang} under-fetched: need {human(need)}, have {human(have)}"
    if len(report["langs"]) == 2:
        ratio = report["langs"]["sr"]["tokens_per_word"] / max(
            report["langs"]["en"]["tokens_per_word"], 1e-6)
        report["ratio"] = ratio
        col = GREEN if ratio <= args.max_ratio else RED
        body.append(f"{fg(DIM)}sr/en{RESET} {fg(col)}{BOLD}{ratio:.2f}{RESET} "
                    f"{fg(DIM)}gate {args.max_ratio}{RESET}")
    dash.body = body
    (out / "tok_report.json").write_text(json.dumps(report, indent=2))
    if report.get("ratio", 0) > args.max_ratio:
        raise SystemExit(f"sr/en ratio {report['ratio']:.2f} exceeds gate")


def stage_encode(args, out, dash):
    tok = Tokenizer(out / "tok.model")
    packed = out / "packed.jsonl"
    if not packed.exists():
        raise SystemExit("run pack first")
    sp = out / "encode_state.json"
    state = json.loads(sp.read_text()) if sp.exists() else {
        "line": 0, "train_tokens": 0, "val_tokens": 0}
    budget = args.en_tokens + args.sr_tokens
    dash.enc = dict(tokens=state["train_tokens"], target=budget, docs=state["line"])
    dash.rate_reset(state["train_tokens"])
    ftr = open(out / "train_ids.bin", "ab")
    fva = open(out / "val_ids.bin", "ab")
    buf = {"train": [], "val": []}
    counts = {"train": state["train_tokens"], "val": state["val_tokens"]}
    last_line = state["line"]

    def flush():
        for key, h in (("train", ftr), ("val", fva)):
            if buf[key]:
                np.asarray(buf[key], dtype=np.int32).tofile(h)
                h.flush()
                counts[key] += len(buf[key])
                buf[key].clear()

    try:
        with open(packed, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i < state["line"]:
                    continue
                last_line = i + 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                ids = tok.encode(row["text"]) + [tok.eos_token_id]
                buf["val" if i % args.val_every == 0 else "train"].extend(ids)
                if len(buf["train"]) + len(buf["val"]) >= CHUNK:
                    flush()
                    state = dict(line=last_line, train_tokens=counts["train"],
                                 val_tokens=counts["val"])
                    sp.write_text(json.dumps(state))
                    dash.enc = dict(tokens=counts["train"], target=budget, docs=last_line)
                    dash.progress(counts["train"])
                    if not hold_for_memory(args.min_free_gb, dash, "encode"):
                        raise MemoryError("encode: low memory")
                if counts["train"] + len(buf["train"]) >= budget:
                    break
    finally:
        flush()
        ftr.close(); fva.close()
        state = dict(line=last_line, train_tokens=counts["train"],
                     val_tokens=counts["val"])
        sp.write_text(json.dumps(state))
        dash.enc = dict(tokens=counts["train"], target=budget, docs=last_line)
    (out / "meta.json").write_text(json.dumps({
        "vocab_size": tok.vocab_size, "masked": False,
        "train_tokens": counts["train"], "val_tokens": counts["val"],
        "sources": [s["name"] for s in SOURCES],
        "transliterated": bool(args.transliterate),
        "en_target": args.en_tokens, "sr_target": args.sr_tokens}, indent=2))
    dash.log(f"encode done: train {counts['train']:,} val {counts['val']:,}")
    if counts["train"] < budget * 0.95:
        dash.note = f"short of budget by {(budget - counts['train']) / 1e9:.2f}B tokens"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=STAGES + ["all"], default="all")
    p.add_argument("--probe", action="store_true",
                   help="verbose single-shard test, no dashboard")
    p.add_argument("--out", default="data/lyra2")
    p.add_argument("--sources", nargs="*", default=[])
    p.add_argument("--force", action="store_true")
    p.add_argument("--vocab-size", type=int, default=32768)
    p.add_argument("--en-tokens", type=float, default=12e9)
    p.add_argument("--sr-tokens", type=float, default=2e9)
    p.add_argument("--tok-sample-chars", type=int, default=200_000_000)
    p.add_argument("--max-ratio", type=float, default=1.8)
    p.add_argument("--min-chars", type=int, default=200)
    p.add_argument("--min-free-gb", type=float, default=2.0)
    p.add_argument("--arrow-batch", type=int, default=512)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--transliterate", action="store_true", default=True)
    p.add_argument("--keep-cyrillic", dest="transliterate", action="store_false")
    p.add_argument("--no-rust", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    if args.probe:
        probe(args)
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dash = Dashboard(out, enabled=sys.stdout.isatty() and not args.plain)
    fn = dict(fetch=stage_fetch, pack=stage_pack, tok=stage_tok, encode=stage_encode)
    todo = STAGES if args.stage == "all" else [args.stage]
    code = 0
    try:
        for s in todo:
            dash.set_stage(s)
            fn[s](args, out, dash)
    except KeyboardInterrupt:
        dash.log("interrupted, state saved")
        code = 130
    except MemoryError as exc:
        dash.error(str(exc))
        code = 1
    except SystemExit as exc:
        dash.log(str(exc))
        code = 1
    except Exception as exc:
        dash.error(f"{type(exc).__name__}: {exc}")
        dash.trace("main")
        code = 1
    finally:
        dash.close()
    if code:
        print(f"\nexited {code}; full tracebacks in {out / 'errors.log'}")
        sys.exit(code)
    print(f"\ncorpus ready in {out.resolve()}")


if __name__ == "__main__":
    main()