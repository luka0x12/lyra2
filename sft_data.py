#!/usr/bin/env python3
"""Pack the curated local SFT corpus into masked train/val token streams.

All inputs are local; nothing is downloaded here:
  - data/SFT/serbian_core.jsonl : 20,000 clean Serbian rows (Latin + diacritics)
  - data/SFT/all.jsonl          : curated English sources, license-filtered
  - data/SFT/lyra.jsonl         : Lyra identity/persona rows (English + Serbian)
  - data/lyra2/SFT/*.jsonl      : hand-written English style rows
  - English synthetic drills    : spelling, letter counting, math, capitals

The mix is balanced by supervised tokens (answer + EOS), not by row count.
Serbian rows are short, so they are oversampled to ~20% of supervised tokens.
English sources have explicit target shares and concise-first ordering so a
single verbose corpus cannot dominate. The val split is taken from unique rows
before any repetition, so it cannot leak into train.

Outputs in data/lyra2/:
  sft_train.bin / sft_train.mask  (int32 ids / uint8 mask, 1 = assistant token)
  sft_val.bin   / sft_val.mask
  sft_report.json

Run: python sft_data.py
"""
import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data import SPECIAL, Tokenizer


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data" / "lyra2"
DEFAULT_SFT_DIR = ROOT / "data" / "SFT"

# Sources that are on disk but deliberately kept out of the training mix.
EXCLUDED_SOURCES = {
    "tulu3": "ODC-BY with non-commercial subsets",
    "openhermes": "no stated dataset license",
    "triviaqa": "dataset card does not state a license",
    "aya_sr": "mixed quality and superseded by serbian_core",
    "aya_collection_sr": "filtered Serbian source not available offline",
    "world_knowledge": "kept for reference; long-form markdown, avg 155 words",
    "serbian_core": "loaded directly from serbian_core.jsonl",
}

ENGLISH_SOURCE_ORDER = [
    "curated_core",
    "nq_open",
    "helpsteer2",
    "tulu_if",
    "aya_en",
    "tulu_math",
    "slimorca",
    "dolly",
    "smol_smoltalk",
    "smoltalk",
    "ultrachat",
    "oasst2_en",
]

# Maximum answer length per English source (words). This keeps replies useful
# without letting the long-form corpora teach essay-length answers to every prompt.
ENGLISH_SOURCE_MAX_WORDS = {
    "lyra": 100,
    "curated_core": 150,
    "style": 200,
    "nq_open": 25,
    "helpsteer2": 140,
    "tulu_if": 150,
    "aya_en": 150,
    "tulu_math": 180,
    "slimorca": 150,
    "dolly": 140,
    "smol_smoltalk": 160,
    "smoltalk": 160,
    "ultrachat": 160,
    "oasst2_en": 150,
    "synthetic_en": 120,
}

# Relative English supervised-token shares. Allocation is water-filled against
# the rows actually available, so missing/failed downloads redistribute cleanly.
ENGLISH_SOURCE_SHARE = {
    "nq_open": 0.06,
    "helpsteer2": 0.115,
    "tulu_if": 0.105,
    "aya_en": 0.085,
    "tulu_math": 0.05,
    "slimorca": 0.075,
    "dolly": 0.12,
    "smol_smoltalk": 0.12,
    "smoltalk": 0.07,
    "ultrachat": 0.07,
    "oasst2_en": 0.07,
    "synthetic_en": 0.06,
}

ENGLISH_FIXED_SOURCES = {"lyra", "curated_core"}

CHAT_RE = re.compile(r"<\|[^|]{1,32}\|>|<<SYS>>|\[INST\]|\[/INST\]")
URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
IDENTITY_CATEGORIES = {
    "identity",
    "creator_training",
    "architecture",
    "lineage",
    "capabilities_limits",
    "persona_misc",
    "greetings_smalltalk",
}

# English synthetic drills (kept from the original sft_data.py, English only)

WORDS = (
    "strawberry raspberry blueberry blackberry cherry banana apple orange lemon "
    "mississippi tennessee necessary occurrence tomorrow assassin bookkeeper "
    "committee success address letter coffee office parallel disappear "
    "recommend separate beautiful beginning weather window garden "
    "kitchen mountain river forest elephant giraffe penguin dolphin monkey "
    "computer keyboard monitor printer program language question answer "
    "hospital teacher student university experiment engineer algorithm "
    "probability multiplication dessert desert accommodate"
).split()
WORDS = [w for w in WORDS if w.isascii() and w.isalpha()]

CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid",
    "Portugal": "Lisbon", "England": "London", "the United Kingdom": "London",
    "Ireland": "Dublin", "Scotland": "Edinburgh", "Greece": "Athens",
    "Austria": "Vienna", "Switzerland": "Bern", "Belgium": "Brussels",
    "the Netherlands": "Amsterdam", "Denmark": "Copenhagen", "Sweden": "Stockholm",
    "Norway": "Oslo", "Finland": "Helsinki", "Poland": "Warsaw",
    "Czech Republic": "Prague", "Hungary": "Budapest", "Romania": "Bucharest",
    "Bulgaria": "Sofia", "Croatia": "Zagreb", "Serbia": "Belgrade",
    "Slovenia": "Ljubljana", "Slovakia": "Bratislava", "Ukraine": "Kyiv",
    "Russia": "Moscow", "Turkey": "Ankara", "Egypt": "Cairo", "Japan": "Tokyo",
    "China": "Beijing", "South Korea": "Seoul", "India": "New Delhi",
    "Thailand": "Bangkok", "Vietnam": "Hanoi", "Indonesia": "Jakarta",
    "Australia": "Canberra", "New Zealand": "Wellington", "Canada": "Ottawa",
    "the United States": "Washington, D.C.", "Mexico": "Mexico City",
    "Brazil": "Brasilia", "Argentina": "Buenos Aires", "Chile": "Santiago",
    "Peru": "Lima", "Colombia": "Bogota", "Cuba": "Havana", "Kenya": "Nairobi",
    "Nigeria": "Abuja", "Morocco": "Rabat", "South Africa": "Pretoria",
    "Saudi Arabia": "Riyadh", "Israel": "Jerusalem", "Iran": "Tehran",
    "Iraq": "Baghdad", "Pakistan": "Islamabad", "Iceland": "Reykjavik",
}

def letter_drills(rng, count):
    out = []
    for _ in range(count):
        word = rng.choice(WORDS)
        letter = rng.choice(sorted(set(word.lower())))
        positions = [i + 1 for i, c in enumerate(word.lower()) if c == letter]
        spelled = "-".join(word.lower())
        total = len(positions)
        question = rng.choice([
            f"How many times does the letter '{letter}' appear in the word '{word}'?",
            f"How many {letter}'s are in '{word}'?",
            f"Count the letter '{letter}' in '{word}'.",
        ])
        pos = ", ".join(map(str, positions))
        answer = (
            f"Spell it out: {spelled}. The letter '{letter}' appears at "
            f"position{'s' if total > 1 else ''} {pos}, so {total} "
            f"time{'s' if total > 1 else ''}."
        )
        out.append((question, answer))
    return out

def spelling_drills(rng, count):
    out = []
    for _ in range(count):
        word = rng.choice(WORDS)
        rev = word[::-1]
        question = rng.choice([
            f"Spell '{word}' backwards.",
            f"What is '{word}' reversed?",
        ])
        answer = (
            f"Letters in order: {'-'.join(word)}, so backwards: "
            f"{'-'.join(rev)}. Answer: {rev}."
        )
        out.append((question, answer))
    return out

def math_drills(rng, count):
    out = []
    for _ in range(count):
        kind = rng.randrange(6)
        if kind == 0:
            a, b = rng.randint(2, 999), rng.randint(2, 999)
            question = rng.choice([f"What is {a} + {b}?", f"{a} + {b} is how much?"])
            hi, lo = a // 10 * 10, a % 10
            answer = (
                f"{a} + {b} = {a + b}. In pieces: {hi} + {b} = {hi + b}, "
                f"then + {lo} = {a + b}."
            )
        elif kind == 1:
            a, b = rng.randint(50, 9999), rng.randint(2, 999)
            question = f"What is {a} - {b}?"
            answer = f"{a} - {b} = {a - b}. Check: {a - b} + {b} = {a}."
        elif kind == 2:
            a, b = rng.randint(2, 99), rng.randint(2, 12)
            question = rng.choice([f"What is {a} x {b}?", f"{a} times {b} is how much?"])
            tens = a // 10 * 10
            answer = (
                f"{a} x {b} = {a * b}. Split it: {tens} x {b} = {tens * b} and "
                f"{a - tens} x {b} = {(a - tens) * b}, together {a * b}."
            )
        elif kind == 3:
            divisor, quotient = rng.randint(2, 12), rng.randint(2, 40)
            dividend = divisor * quotient
            question = f"What is {dividend} divided by {divisor}?"
            answer = f"{dividend} / {divisor} = {quotient}, because {quotient} x {divisor} = {dividend}."
        elif kind == 4:
            percent = rng.choice([5, 10, 15, 20, 25, 50])
            base = rng.randint(2, 60) * 20
            value = base * percent / 100
            question = f"What is {percent}% of {base}?"
            answer = f"{percent}% of {base} = {base} x {percent / 100:g} = {value:g}."
        else:
            a = rng.randint(1, 20) + rng.choice([0.9, 0.11, 0.25, 0.8])
            b = rng.randint(1, 20) + rng.choice([0.11, 0.9, 0.75, 0.2])
            if a == b:
                b += 0.5
            big, small = max(a, b), min(a, b)
            question = f"Which is larger, {a:g} or {b:g}?"
            answer = (
                f"{big:g} is larger. Compare whole parts first, then decimals "
                f"digit by digit: {big:g} > {small:g}."
            )
        out.append((question, answer))
    return out


def capital_drills(rng, count):
    out = []
    for _ in range(count):
        country, capital = rng.choice(list(CAPITALS.items()))
        question = rng.choice([
            f"What is the capital of {country}?",
            f"The capital of {country} is what?",
            f"Name the capital city of {country}.",
        ])
        answer = rng.choice([
            f"The capital of {country} is {capital}.",
            f"{capital}.",
        ])
        out.append((question, answer))
    return out


def synthetic_english(scale, rng):
    counts = {
        "letter": int(6000 * scale),
        "spelling": int(3000 * scale),
        "math": int(10000 * scale),
        "capital": int(2000 * scale),
    }
    rows = []
    for kind, count in counts.items():
        if count <= 0:
            continue
        generator = {
            "letter": letter_drills,
            "spelling": spelling_drills,
            "math": math_drills,
            "capital": capital_drills,
        }[kind]
        for question, answer in generator(rng, count):
            rows.append({
                "question": question,
                "answer": answer,
                "language": "en",
                "source": "synthetic_en",
                "category": f"drill:{kind}",
            })
    return rows

# Loading and validation

def norm_key(text):
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def clean_text(text):
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_pair(question, answer, language, max_question_chars=800, max_answer_chars=4000,
               max_answer_words=None):
    question = clean_text(question).replace("\n", " ")
    answer = clean_text(answer)
    if not question or not answer:
        return None
    if len(question) > max_question_chars or len(answer) > max_answer_chars:
        return None
    if max_answer_words is not None and len(answer.split()) > max_answer_words:
        return None
    joined = question + "\n" + answer
    if CHAT_RE.search(joined) or URL_RE.search(joined) or CTRL_RE.search(joined):
        return None
    if "\ufffd" in joined or CJK_RE.search(joined) or CYRILLIC_RE.search(joined):
        return None
    return question, answer


def make_row(question, answer, language, source, category=None, quality=None):
    row = {
        "question": question,
        "answer": answer,
        "language": language,
        "source": source,
    }
    if category:
        row["category"] = category
    if quality is not None:
        row["quality"] = quality
    return row


def load_serbian_rows(sft_dir):
    path = sft_dir / "serbian_core.jsonl"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run `python serbian_sft.py` or "
            "`python data_sft.py --local-only` first"
        )
    rows = []
    skipped = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            cleaned = clean_pair(raw.get("question"), raw.get("answer"), "sr")
            if cleaned is None:
                skipped += 1
                continue
            question, answer = cleaned
            rows.append(make_row(
                question, answer, "sr",
                raw.get("source") or "serbian_core",
                raw.get("category") or "serbian_core",
            ))
    return rows, skipped


def load_lyra_rows(sft_dir):
    path = sft_dir / "lyra.jsonl"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run `python gen_lyra_sft.py --mode local` or "
            "`python gen_lyra_sft.py --mode api` first"
        )
    rows = []
    loaded_by_language = Counter()
    skipped = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(raw, dict):
                skipped += 1
                continue
            language = raw.get("language")
            category = clean_text(raw.get("category"))
            if language not in {"en", "sr"} or category not in IDENTITY_CATEGORIES:
                skipped += 1
                continue
            cleaned = clean_pair(
                raw.get("question"),
                raw.get("answer"),
                language,
                max_question_chars=500,
                max_answer_chars=1800,
                max_answer_words=ENGLISH_SOURCE_MAX_WORDS["lyra"] if language == "en" else None,
            )
            if cleaned is None:
                skipped += 1
                continue
            question, answer = cleaned
            rows.append(make_row(question, answer, language, "lyra", category))
            loaded_by_language[language] += 1
    return rows, skipped, {
        "en": loaded_by_language.get("en", 0),
        "sr": loaded_by_language.get("sr", 0),
    }

def load_style_rows(style_dir):
    rows = []
    malformed = 0
    if not style_dir.exists():
        return rows, malformed
    for path in sorted(style_dir.glob("*.jsonl")):
        if path.name.startswith("all_"):
            continue
        for line in open(path, encoding="utf-8"):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            cleaned = clean_pair(
                raw.get("question"), raw.get("answer"), "en",
                max_answer_words=ENGLISH_SOURCE_MAX_WORDS["style"],
            )
            if cleaned is None:
                continue
            question, answer = cleaned
            rows.append(make_row(question, answer, "en", f"style:{path.stem}", "style"))
    return rows, malformed

def load_all_rows(sft_dir):
    path = sft_dir / "all.jsonl"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run `python data_sft.py --local-only` first"
        )
    by_source = defaultdict(list)
    raw_counts = Counter()
    skipped = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            source = raw.get("source") or "unknown"
            raw_counts[source] += 1
            if source in EXCLUDED_SOURCES or source == "serbian_core":
                continue
            by_source[source].append(raw)
    return by_source, raw_counts, skipped

def dedupe(rows):
    seen = set()
    out = []
    for row in rows:
        key = norm_key(row["question"])
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out

def allocate_counts(sizes, total, min_each=1):
    total = min(total, sum(sizes.values()))
    counts = {key: 0 for key in sizes}
    if total <= 0:
        return counts
    for key, size in sizes.items():
        counts[key] = min(size, max(min_each, int(total * size / sum(sizes.values()))))
    while sum(counts.values()) < total:
        candidates = [key for key in sizes if counts[key] < sizes[key]]
        if not candidates:
            break
        key = max(candidates, key=lambda k: total * sizes[k] / sum(sizes.values()) - counts[k])
        counts[key] += 1
    while sum(counts.values()) > total:
        candidates = [key for key in sizes if counts[key] > min_each]
        if not candidates:
            candidates = [key for key in sizes if counts[key] > 0]
        key = max(candidates, key=lambda k: counts[k] - total * sizes[k] / sum(sizes.values()))
        counts[key] -= 1
    return counts

def stratified_sample(rows, count, key_fn, rng):
    if count <= 0:
        return []
    groups = defaultdict(list)
    for row in rows:
        groups[key_fn(row)].append(row)
    for group in groups.values():
        rng.shuffle(group)
    allocation = allocate_counts({key: len(group) for key, group in groups.items()}, count)
    picked = []
    for key in sorted(groups):
        picked.extend(groups[key][:allocation[key]])
    rng.shuffle(picked)
    return picked

# Packing

def encode_split(instances, tok, block):
    ids, mask = [], []
    supervised_by_language = Counter()
    answer_spans = []
    offset = 0
    for row in instances:
        prompt_ids = tok.encode("<|user|>" + row["question"] + "<|assistant|>")
        answer_ids = tok.encode(row["answer"]) + [SPECIAL["<eos>"]]
        ids.extend(prompt_ids)
        ids.extend(answer_ids)
        mask.extend([0] * len(prompt_ids))
        mask.extend([1] * len(answer_ids))
        supervised_by_language[row["language"]] += len(answer_ids)
        answer_spans.append((offset + len(prompt_ids), offset + len(prompt_ids) + len(answer_ids), row["language"]))
        offset += len(prompt_ids) + len(answer_ids)
    usable = (len(ids) - 1) // block * block + 1
    if usable <= block + 2:
        raise SystemExit(
            f"split is too small to pack: {len(ids):,} tokens for block {block}"
        )
    for start, end, language in reversed(answer_spans):
        if end <= usable:
            break
        overlap = min(end, len(ids)) - max(start, usable)
        if overlap > 0:
            supervised_by_language[language] -= overlap
    return (
        np.asarray(ids[:usable], dtype=np.int32),
        np.asarray(mask[:usable], dtype=np.uint8),
        dict(supervised_by_language),
    )

def token_stats(tok, rows, max_row_tokens):
    kept = []
    too_long = 0
    for row in rows:
        prompt_tokens = len(tok.encode("<|user|>" + row["question"] + "<|assistant|>"))
        answer_tokens = len(tok.encode(row["answer"])) + 1
        if prompt_tokens + answer_tokens > max_row_tokens:
            too_long += 1
            continue
        row = dict(row)
        row["prompt_tokens"] = prompt_tokens
        row["supervised_tokens"] = answer_tokens
        kept.append(row)
    return kept, too_long

def build_split(rows, budget):
    """Greedily take rows until adding the next one would exceed budget."""
    picked = []
    used = 0
    for row in rows:
        if used + row["supervised_tokens"] <= budget:
            picked.append(row)
            used += row["supervised_tokens"]
    return picked, used

def split_take(rows, budget):
    """Take rows up to budget and also return the rows left behind."""
    picked, remaining, used = [], [], 0
    for row in rows:
        cost = row["supervised_tokens"]
        if used + cost <= budget:
            picked.append(row)
            used += cost
        else:
            remaining.append(row)
    return picked, remaining, used

def prioritize_english_rows(rows, rng):
    """Put concise, high-quality rows first while preserving source diversity."""
    concise, longer = [], []
    for row in rows:
        words = len(row["answer"].split())
        if row["source"] in {"nq_open", "synthetic_en"} or words <= 110:
            concise.append(row)
        else:
            longer.append(row)

    def order(bucket):
        quality = [row for row in bucket
                   if isinstance(row.get("quality"), (int, float))]
        plain = [row for row in bucket
                 if not isinstance(row.get("quality"), (int, float))]
        if quality:
            quality.sort(key=lambda row: (-float(row["quality"]), rng.random()))
        rng.shuffle(plain)
        return quality + plain

    return order(concise) + order(longer)

def allocate_english_budget(available, budget, shares, fixed_sources):
    """Water-fill English supervised tokens across sources with soft shares."""
    alloc = {source: 0 for source in available}
    remaining = max(0, budget)
    fixed = [source for source in sorted(available)
             if source in fixed_sources or source.startswith("style:")]
    for source in fixed:
        take = min(available[source], remaining)
        alloc[source] = take
        remaining -= take
    if remaining <= 0:
        return alloc

    active = {
        source: float(shares.get(source, 0.05))
        for source in available
        if source not in fixed and available[source] > 0
    }
    active = {source: weight for source, weight in active.items() if weight > 0}
    while remaining > 0 and active:
        total_weight = sum(active.values())
        saturated = [
            source for source, weight in active.items()
            if available[source] <= remaining * weight / total_weight
        ]
        if saturated:
            for source in saturated:
                take = min(available[source], remaining)
                alloc[source] = take
                remaining -= take
                active.pop(source)
            continue

        desired = {
            source: remaining * weight / total_weight
            for source, weight in active.items()
        }
        for source, target in desired.items():
            alloc[source] = min(available[source], int(target))
        residual = remaining - sum(alloc[source] for source in active)
        ranked = sorted(
            active,
            key=lambda source: (desired[source] - int(desired[source]), active[source]),
            reverse=True,
        )
        for source in ranked:
            if residual <= 0:
                break
            room = available[source] - alloc[source]
            take = min(room, residual)
            alloc[source] += take
            residual -= take
        remaining = residual
        break
    return alloc

def balanced_val_sample(rows, count, rng):
    """Round-robin by source so validation reflects every style of request."""
    if count <= 0:
        return []
    groups = defaultdict(list)
    for row in rows:
        if row["source"] in {"lyra", "curated_core"}:
            continue
        key = "style" if row["source"].startswith("style:") else row["source"]
        groups[key].append(row)
    keys = sorted(groups)
    for key in keys:
        rng.shuffle(groups[key])
    picked = []
    cursor = {key: 0 for key in keys}
    while len(picked) < count:
        progressed = False
        for key in keys:
            if len(picked) >= count:
                break
            index = cursor[key]
            if index < len(groups[key]):
                picked.append(groups[key][index])
                cursor[key] = index + 1
                progressed = True
        if not progressed:
            break
    rng.shuffle(picked)
    return picked

def summarize_instances(instances):
    by_language = defaultdict(lambda: {
        "instances": 0, "supervised_tokens": 0, "answer_words": 0, "unique_questions": set(),
    })
    by_source = defaultdict(lambda: {
        "instances": 0, "supervised_tokens": 0, "answer_words": 0,
    })
    for row in instances:
        answer_words = len(row["answer"].split())
        language = by_language[row["language"]]
        language["instances"] += 1
        language["supervised_tokens"] += row["supervised_tokens"]
        language["answer_words"] += answer_words
        language["unique_questions"].add(norm_key(row["question"]))
        source = by_source[row["source"]]
        source["instances"] += 1
        source["supervised_tokens"] += row["supervised_tokens"]
        source["answer_words"] += answer_words
    out = {
        "instances": len(instances),
        "unique_questions": len({norm_key(row["question"]) for row in instances}),
        "supervised_tokens": sum(row["supervised_tokens"] for row in instances),
        "by_language": {},
        "by_source": {},
    }
    for language, values in sorted(by_language.items()):
        out["by_language"][language] = {
            "instances": values["instances"],
            "unique_questions": len(values["unique_questions"]),
            "supervised_tokens": values["supervised_tokens"],
            "avg_supervised_tokens": round(values["supervised_tokens"] / max(1, values["instances"]), 2),
            "avg_answer_words": round(values["answer_words"] / max(1, values["instances"]), 2),
        }
    for source, values in sorted(by_source.items()):
        instances_count = values["instances"]
        out["by_source"][source] = {
            "instances": instances_count,
            "supervised_tokens": values["supervised_tokens"],
            "avg_supervised_tokens": round(
                values["supervised_tokens"] / max(1, instances_count), 2),
            "avg_answer_words": round(values["answer_words"] / max(1, instances_count), 2),
        }
    return out

def main(argv=None):
    parser = argparse.ArgumentParser(description="Pack the curated local SFT mix")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--sft-dir", default=str(DEFAULT_SFT_DIR))
    parser.add_argument("--style-dir", default=None, help="defaults to <data-dir>/SFT")
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--serbian-frac", type=float, default=0.20,
                        help="target Serbian share of supervised tokens (default 0.20)")
    parser.add_argument("--total-supervised-tokens", type=int, default=5_000_000,
                        help="total supervised token budget for train (answer + EOS)")
    parser.add_argument("--val-sr", type=int, default=300)
    parser.add_argument("--val-en", type=int, default=300)
    parser.add_argument("--synthetic-scale", type=float, default=0.5,
                        help="scale English synthetic drills; 0 disables them")
    parser.add_argument("--max-row-tokens", type=int, default=1800,
                        help="drop rows whose prompt+answer exceed this many tokens")
    args = parser.parse_args(argv)

    if not 0.0 < args.serbian_frac < 1.0:
        raise SystemExit("--serbian-frac must be between 0 and 1")
    if not 0.15 <= args.serbian_frac <= 0.25:
        print(f"warning: --serbian-frac {args.serbian_frac:.2f} is outside the 0.15-0.25 target range")
    if args.total_supervised_tokens <= 0:
        raise SystemExit("--total-supervised-tokens must be positive")

    data_dir = Path(args.data_dir).resolve()
    sft_dir = Path(args.sft_dir).resolve()
    style_dir = Path(args.style_dir).resolve() if args.style_dir else data_dir / "SFT"
    tok = Tokenizer(data_dir / "tok.model")
    rng = random.Random(args.seed)

    # load and dedupe (Serbian first so its phrasings win ties)
    sr_rows, sr_skipped = load_serbian_rows(sft_dir)
    lyra_rows, lyra_skipped, lyra_loaded = load_lyra_rows(sft_dir)
    style_rows, style_malformed = load_style_rows(style_dir)
    by_source, raw_counts, all_skipped = load_all_rows(sft_dir)
    synthetic_rows = synthetic_english(args.synthetic_scale, rng) if args.synthetic_scale > 0 else []

    curated_sr = []
    curated_en = []
    for raw in by_source.get("curated_core", []):
        language = "sr" if raw.get("language") == "sr" else "en"
        max_words = ENGLISH_SOURCE_MAX_WORDS["curated_core"] if language == "en" else None
        cleaned = clean_pair(raw.get("question"), raw.get("answer"), language,
                             max_answer_words=max_words)
        if cleaned is None:
            continue
        question, answer = cleaned
        row = make_row(question, answer, language, "curated_core", "curated")
        (curated_sr if language == "sr" else curated_en).append(row)

    lyra_sr = [row for row in lyra_rows if row["language"] == "sr"]
    lyra_en = [row for row in lyra_rows if row["language"] == "en"]

    english_rows = []
    for row in lyra_en:
        english_rows.append(row)
    for raw in curated_en:
        english_rows.append(raw)
    for row in style_rows:
        english_rows.append(row)
    for source in ENGLISH_SOURCE_ORDER:
        if source == "curated_core":
            continue
        max_words = ENGLISH_SOURCE_MAX_WORDS.get(source, 180)
        for raw in by_source.get(source, []):
            cleaned = clean_pair(raw.get("question"), raw.get("answer"), "en",
                                 max_answer_words=max_words)
            if cleaned is None:
                continue
            question, answer = cleaned
            english_rows.append(make_row(
                question, answer, "en", source, raw.get("category"), raw.get("quality"),
            ))
    for row in synthetic_rows:
        english_rows.append(row)

    sr_rows = dedupe(lyra_sr + sr_rows + curated_sr)
    english_rows = dedupe(english_rows)

    # hold out val from unique rows before any repetition
    # Keep the tiny hand-curated/identity seed sets in train: they carry the
    # canonical facts and persona examples that must never be held out.
    sr_val_pool = [row for row in sr_rows if row["source"] not in {"lyra", "curated_core"}]
    en_val_pool = [row for row in english_rows if row["source"] not in {"lyra", "curated_core"}]
    val_sr = stratified_sample(
        sr_val_pool, args.val_sr, lambda r: r.get("category", r["source"]), rng)
    val_en = balanced_val_sample(en_val_pool, args.val_en, rng)
    val_keys = {norm_key(row["question"]) for row in val_sr + val_en}
    sr_train_raw = [row for row in sr_rows if norm_key(row["question"]) not in val_keys]
    en_train_raw = [row for row in english_rows if norm_key(row["question"]) not in val_keys]

    # tokenize once for exact budgeting
    sr_train, sr_too_long = token_stats(tok, sr_train_raw, args.max_row_tokens)
    en_train, en_too_long = token_stats(tok, en_train_raw, args.max_row_tokens)
    val_sr, _ = token_stats(tok, val_sr, args.max_row_tokens)
    val_en, _ = token_stats(tok, val_en, args.max_row_tokens)

    sr_train_tokens = sum(row["supervised_tokens"] for row in sr_train)
    if sr_train_tokens == 0:
        raise SystemExit("no usable Serbian training rows after filtering")
    target_sr_tokens = int(args.total_supervised_tokens * args.serbian_frac)

    # Serbian instances: balanced full passes plus a partial pass
    sr_instances = []
    if target_sr_tokens >= sr_train_tokens:
        full_passes = target_sr_tokens // sr_train_tokens
        for _ in range(full_passes):
            sr_instances.extend(sr_train)
        remaining = target_sr_tokens - sum(row["supervised_tokens"] for row in sr_instances)
        order = list(sr_train)
        rng.shuffle(order)
        for row in order:
            if row["supervised_tokens"] > remaining:
                continue
            sr_instances.append(row)
            remaining -= row["supervised_tokens"]
    else:
        order = list(sr_train)
        rng.shuffle(order)
        sr_instances, _ = build_split(order, target_sr_tokens)

    actual_sr_tokens = sum(row["supervised_tokens"] for row in sr_instances)
    en_budget = int(round(actual_sr_tokens * (1.0 - args.serbian_frac) / args.serbian_frac))

    # English instances: water-fill per-source supervised token shares
    en_by_source = defaultdict(list)
    for row in en_train:
        en_by_source[row["source"]].append(row)
    for source in en_by_source:
        en_by_source[source] = prioritize_english_rows(en_by_source[source], rng)
    available_en = {
        source: sum(row["supervised_tokens"] for row in rows)
        for source, rows in en_by_source.items()
    }
    english_alloc = allocate_english_budget(
        available_en, en_budget, ENGLISH_SOURCE_SHARE, ENGLISH_FIXED_SOURCES,
    )
    en_instances = []
    leftover_pool = []
    for source in sorted(en_by_source):
        picked, remaining_rows, _ = split_take(en_by_source[source], english_alloc[source])
        en_instances.extend(picked)
        leftover_pool.extend(remaining_rows)
    used_en = sum(row["supervised_tokens"] for row in en_instances)
    if used_en < en_budget and leftover_pool:
        leftover_pool.sort(key=lambda row: len(row["answer"].split()))
        extra, extra_used = build_split(leftover_pool, en_budget - used_en)
        en_instances.extend(extra)
        used_en += extra_used
    actual_en_tokens = sum(row["supervised_tokens"] for row in en_instances)

    total_supervised = actual_sr_tokens + actual_en_tokens
    actual_frac = actual_sr_tokens / max(1, total_supervised)
    if abs(actual_frac - args.serbian_frac) > 0.02:
        raise SystemExit(
            f"could not hit Serbian share: wanted {args.serbian_frac:.3f}, "
            f"got {actual_frac:.3f} ({actual_sr_tokens:,} sr / {actual_en_tokens:,} en)"
        )

    train_instances = sr_instances + en_instances
    rng.shuffle(train_instances)
    val_instances = val_sr + val_en
    rng.shuffle(val_instances)

    # pack
    train_ids, train_mask, train_lang = encode_split(train_instances, tok, args.block)
    val_ids, val_mask, val_lang = encode_split(val_instances, tok, args.block)

    data_dir.mkdir(parents=True, exist_ok=True)
    train_ids.tofile(data_dir / "sft_train.bin")
    train_mask.tofile(data_dir / "sft_train.mask")
    val_ids.tofile(data_dir / "sft_val.bin")
    val_mask.tofile(data_dir / "sft_val.mask")

    train_summary = summarize_instances(train_instances)
    val_summary = summarize_instances(val_instances)
    train_summary["packed_tokens"] = int(len(train_ids))
    train_summary["packed_supervised_tokens"] = int(train_mask.sum())
    train_summary["packed_prompt_tokens"] = int(len(train_mask) - train_mask.sum())
    train_summary["supervised_share_of_packed"] = round(float(train_mask.mean()), 6)
    packed_sr = int(train_lang.get("sr", 0))
    packed_en = int(train_lang.get("en", 0))
    packed_total = max(1, packed_sr + packed_en)
    train_summary["packed_supervised_by_language"] = {"sr": packed_sr, "en": packed_en}
    train_summary["serbian_share_of_supervised"] = round(packed_sr / packed_total, 6)
    train_summary["english_share_of_supervised"] = round(packed_en / packed_total, 6)
    selected_en_by_source = Counter()
    for row in en_instances:
        selected_en_by_source[row["source"]] += row["supervised_tokens"]
    train_summary["english_mix"] = {
        "target_shares": ENGLISH_SOURCE_SHARE,
        "available_supervised_tokens": dict(sorted(available_en.items())),
        "allocated_supervised_tokens": dict(sorted(english_alloc.items())),
        "selected_supervised_tokens": dict(sorted(selected_en_by_source.items())),
    }
    val_summary["packed_tokens"] = int(len(val_ids))
    val_summary["packed_supervised_tokens"] = int(val_mask.sum())
    val_summary["packed_supervised_by_language"] = {
        "sr": int(val_lang.get("sr", 0)),
        "en": int(val_lang.get("en", 0)),
    }

    sr_counts = Counter(norm_key(row["question"]) for row in sr_instances)
    repetition = {
        "unique_rows": len(sr_counts),
        "instances": len(sr_instances),
        "mean_copies": round(len(sr_instances) / max(1, len(sr_counts)), 2),
        "min_copies": min(sr_counts.values()) if sr_counts else 0,
        "max_copies": max(sr_counts.values()) if sr_counts else 0,
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seed": args.seed,
            "block": args.block,
            "target_serbian_fraction": args.serbian_frac,
            "total_supervised_tokens_budget": args.total_supervised_tokens,
            "val_sr": args.val_sr,
            "val_en": args.val_en,
            "synthetic_scale": args.synthetic_scale,
            "max_row_tokens": args.max_row_tokens,
            "tokenizer_vocab": tok.vocab_size,
        },
        "inputs": {
            "serbian_rows_loaded": len(sr_rows),
            "serbian_rows_skipped": sr_skipped,
            "english_rows_loaded": len(english_rows),
            "identity_rows_loaded": lyra_loaded,
            "identity_rows_skipped": lyra_skipped,
            "style_rows_malformed": style_malformed,
            "all_jsonl_skipped_lines": all_skipped,
            "too_long": {"sr": sr_too_long, "en": en_too_long},
            "raw_source_counts": dict(sorted(raw_counts.items())),
            "excluded_sources": EXCLUDED_SOURCES,
        },
        "serbian_repetition": repetition,
        "train": train_summary,
        "val": val_summary,
    }
    report_path = data_dir / "sft_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"[sft] loaded {len(sr_rows):,} sr rows, {len(english_rows):,} en rows "
          f"({len(synthetic_rows):,} synthetic)")
    print(f"[sft] val: {len(val_instances):,} conversations "
          f"({val_summary['by_language'].get('sr', {}).get('instances', 0)} sr, "
          f"{val_summary['by_language'].get('en', {}).get('instances', 0)} en), "
          f"{len(val_ids):,} tokens")
    print(f"[sft] train: {len(train_instances):,} conversations, "
          f"{len(train_ids):,} tokens, {int(train_mask.sum()):,} supervised "
          f"({train_mask.mean() * 100:.1f}%)")
    print(f"[sft] supervised mix (packed): sr {packed_sr:,} ({packed_sr / packed_total * 100:.2f}%), "
          f"en {packed_en:,} ({packed_en / packed_total * 100:.2f}%)")
    print(f"[sft] Serbian rows: {repetition['unique_rows']:,} unique, "
          f"{repetition['instances']:,} instances, {repetition['mean_copies']:.2f}x mean "
          f"({repetition['min_copies']}x-{repetition['max_copies']}x)")
    print(f"[sft] wrote {data_dir / 'sft_train.bin'} ({len(train_ids) * 4:,} bytes), "
          f"{data_dir / 'sft_train.mask'}, {data_dir / 'sft_val.bin'}, "
          f"{data_dir / 'sft_val.mask'}, {report_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())