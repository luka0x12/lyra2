#!/usr/bin/env python3
"""Download and curate instruction-tuning data for Lyra-2 SPAN Instruct.

Raw downloads and caches stay under data/SFT/. Normalized sources are written
as JSONL with question, answer, source and language fields, followed by a
deduplicated, shuffled all.jsonl and a manifest.json summary.

Run:
  python data_sft.py
  python data_sft.py --local-only
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data import CYR2LAT


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "data" / "SFT"
WORLD_KNOWLEDGE_PATH = ROOT / "world_knowledge.jsonl"

DEFAULT_LIMITS = {
    "serbian_core": 20000,
    "smol_smoltalk": 40000,
    "smoltalk": 15000,
    "ultrachat": 15000,
    "dolly": 10000,
    "oasst2_en": 10000,
    "nq_open": 30000,
    "helpsteer2": 8000,
    "tulu_if": 8000,
    "aya_en": 8000,
    "tulu_math": 5000,
    "slimorca": 8000,
}

SOURCE_ORDER = [
    "curated_core",
    "serbian_core",
    "world_knowledge",
    "nq_open",
    "helpsteer2",
    "tulu_if",
    "aya_en",
    "tulu_math",
    "slimorca",
    "smol_smoltalk",
    "smoltalk",
    "ultrachat",
    "dolly",
    "oasst2_en",
]

SOURCE_FILES = {
    "curated_core": "curated_core.jsonl",
    "serbian_core": "serbian_core.jsonl",
    "world_knowledge": "world_knowledge.jsonl",
    "smol_smoltalk": "smol_smoltalk_en.jsonl",
    "smoltalk": "smoltalk_en.jsonl",
    "ultrachat": "ultrachat_en.jsonl",
    "dolly": "dolly_en.jsonl",
    "oasst2_en": "oasst2_en.jsonl",
    "oasst2_sr": "oasst2_sr.jsonl",
    "nq_open": "nq_open_en.jsonl",
    "helpsteer2": "helpsteer2_en.jsonl",
    "tulu_if": "tulu_if_en.jsonl",
    "aya_en": "aya_en.jsonl",
    "tulu_math": "tulu_math_en.jsonl",
    "slimorca": "slimorca_en.jsonl",
}

# Expected licenses read from dataset cards. Remote downloads are refused when
# the card is missing or declares a different license.
SOURCE_REPO_LICENSES = {
    "smol_smoltalk": ("HuggingFaceTB/smol-smoltalk", "apache-2.0"),
    "smoltalk": ("HuggingFaceTB/smoltalk", "mixed"),
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "mit"),
    "dolly": ("databricks/databricks-dolly-15k", "cc-by-sa-3.0"),
    "oasst2_en": ("OpenAssistant/oasst2", "apache-2.0"),
    "nq_open": ("google-research-datasets/nq_open", "cc-by-sa-3.0"),
    "helpsteer2": ("nvidia/HelpSteer2", "cc-by-4.0"),
    "tulu_if": ("allenai/tulu-3-sft-personas-instruction-following", "odc-by"),
    "tulu_math": ("allenai/tulu-3-sft-personas-math-grade", "odc-by"),
    "aya_en": ("CohereForAI/aya_dataset", "apache-2.0"),
    "slimorca": ("Open-Orca/SlimOrca", "mit"),
}

# A few AllenAI subset cards omit the license field even though the official
# parent mixture card explicitly lists the subset and its license. Require the
# parent card to name the exact subset repository on the same line as the
# expected license before accepting that provenance.
SOURCE_LICENSE_PROVENANCE = {
    "tulu_math": ("allenai/tulu-3-sft-mixture", "odc-by"),
}

LICENSE_ALIASES = {
    "apache-2": "apache-2.0",
    "apache 2": "apache-2.0",
    "apache 2.0": "apache-2.0",
    "apache-2.0": "apache-2.0",
    "apache license 2.0": "apache-2.0",
    "mit": "mit",
    "mit license": "mit",
    "cc-by-4.0": "cc-by-4.0",
    "cc-by-4.0-only": "cc-by-4.0",
    "cc by 4.0": "cc-by-4.0",
    "cc-by-sa-3.0": "cc-by-sa-3.0",
    "cc by-sa 3.0": "cc-by-sa-3.0",
    "cc-by-sa 3.0": "cc-by-sa-3.0",
    "odc-by": "odc-by",
    "odc-by-1.0": "odc-by",
    "odc by 1.0": "odc-by",
    "odc by": "odc-by",
}

KNOWN_LICENSES = frozenset(LICENSE_ALIASES.values())

LICENSE_PROSE_PATTERNS = (
    ("apache-2.0", re.compile(
        r"\bapache(?:\s+license)?[,\s-]*v?(?:ersion\s+)?2(?:\.0)?\b",
        re.IGNORECASE)),
    ("mit", re.compile(
        r"\bmit\b",
        re.IGNORECASE)),
    ("cc-by-sa-3.0", re.compile(
        r"\b(?:cc[-\s]by[-\s]sa[-\s]3\.0|creative\s+commons\s+"
        r"attribution[-\s]sharealike\s+3\.0)\b",
        re.IGNORECASE)),
    ("cc-by-4.0", re.compile(
        r"\b(?:cc[-\s]by[-\s]4\.0|creative\s+commons\s+attribution\s+"
        r"4\.0)\b",
        re.IGNORECASE)),
    ("odc-by", re.compile(
        r"\b(?:odc[-\s]by(?:[-\s]1\.0)?|open\s+data\s+commons\s+"
        r"attribution(?:\s+license)?(?:\s+1\.0)?)\b",
        re.IGNORECASE)),
)

LICENSE_SECTION_HEADING_RE = re.compile(
    r"(?im)^#{1,6}\s+[^\n]*licen[cs]e[^\n]*$")
LICENSE_SENTENCE_RE = re.compile(
    r"\b(?:released|distributed|available|provided|licen[cs]ed)\b[^.\n]*"
    r"\b(?:under|as)\b|\blicen[cs]e\s*:",
    re.IGNORECASE)
LICENSE_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|un)\s*licen[cs]ed\b|"
    r"\b(?:no|not\s+under\s+(?:a|any))\s+licen[cs]e\b",
    re.IGNORECASE)

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
CHAT_RE = re.compile(r"<\|[^|]{1,32}\|>|<<SYS>>|\[INST\]|\[/INST\]")
TABLE_RE = re.compile(r"(?m)^\s*\|.*\|\s*$")
HEADING_RE = re.compile(r"(?m)^#{1,6}\s+")
FENCE_RE = re.compile(r"```")
URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TRAIL_RE = re.compile(r"[ \t]+$")
BLANK_RE = re.compile(r"\n{3,}")
PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
TERMINAL_RE = re.compile(r"[.!?][\"'\u201d\u2019)]*$")


class Reservoir:
    def __init__(self, limit, rng):
        self.limit = max(1, int(limit))
        self.rng = rng
        self.items = []
        self.seen = 0

    def add(self, item):
        self.seen += 1
        if len(self.items) < self.limit:
            self.items.append(item)
            return
        slot = self.rng.randrange(self.seen)
        if slot < self.limit:
            self.items[slot] = item


def normalize_text(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    text = value.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2014", " - ").replace("\u2013", " - ")
    text = CTRL_RE.sub("", text)
    text = "\n".join(TRAIL_RE.sub("", line) for line in text.split("\n"))
    text = BLANK_RE.sub("\n\n", text)
    return text.strip()


def word_count(text):
    return len(text.split())


def ascii_ratio(text):
    if not text:
        return 0.0
    return sum(ord(ch) < 128 for ch in text) / len(text)


def norm_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def ensure_period(text):
    text = text.strip()
    if not text:
        return text
    if text[-1] not in ".!?":
        text += "."
    return text


def first_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item
    return ""


def truthy(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def make_row(question, answer, source, language, **extra):
    row = {
        "question": question,
        "answer": answer,
        "source": source,
        "language": language,
    }
    for key, value in extra.items():
        if value is not None:
            row[key] = value
    return row


def validate_pair(
    question,
    answer,
    source,
    language,
    *,
    max_chars=3000,
    max_question_chars=1200,
    max_answer_chars=3000,
    max_words=350,
    min_ascii=0.95,
    allow_markdown=True,
    reject_urls=False,
):
    question = normalize_text(question)
    answer = normalize_text(answer)
    if language == "sr":
        question = normalize_text(question.translate(CYR2LAT))
        answer = normalize_text(answer.translate(CYR2LAT))
    if not question or not answer:
        return None
    if len(question) > max_question_chars or len(answer) > max_answer_chars:
        return None
    if len(question) + len(answer) > max_chars:
        return None
    if word_count(answer) > max_words:
        return None
    joined = question + "\n" + answer
    if CJK_RE.search(joined) or CHAT_RE.search(joined) or "\ufffd" in joined:
        return None
    if ascii_ratio(joined) < min_ascii:
        return None
    if reject_urls and URL_RE.search(joined):
        return None
    if not allow_markdown and (HEADING_RE.search(answer) or TABLE_RE.search(answer) or FENCE_RE.search(answer)):
        return None
    return make_row(question, answer, source, language)


def extract_messages(row):
    raw = row.get("messages")
    if raw is None:
        raw = row.get("conversations")
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, list):
        return None
    messages = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        role = item.get("role") or item.get("from") or item.get("speaker")
        content = item.get("content")
        if content is None:
            content = item.get("value")
        if content is None:
            content = item.get("text")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        role = role.strip().lower()
        if role in {"user", "human"}:
            role = "user"
        elif role in {"assistant", "gpt", "bot", "model"}:
            role = "assistant"
        elif role in {"system"}:
            role = "system"
        else:
            return None
        messages.append((role, content))
    return messages


def extract_chat_pair(row, require_exact_two=False, max_system_chars=0):
    messages = extract_messages(row)
    if not messages:
        return None
    system_texts = [content for role, content in messages if role == "system"]
    if system_texts:
        if max_system_chars <= 0:
            return None
        if any(len(normalize_text(text)) > max_system_chars for text in system_texts):
            return None
    non_system = [(role, content) for role, content in messages if role != "system"]
    if require_exact_two:
        if len(non_system) != 2 or non_system[0][0] != "user" or non_system[1][0] != "assistant":
            return None
        return non_system[0][1], non_system[1][1]
    for index in range(len(non_system) - 1):
        if non_system[index][0] == "user" and non_system[index + 1][0] == "assistant":
            return non_system[index][1], non_system[index + 1][1]
    return None


def extract_qa_fields(row):
    question = ""
    for key in ("inputs", "input", "instruction", "question", "prompt", "q"):
        if row.get(key) is not None:
            question = first_text(row.get(key))
            if question:
                break
    answer = ""
    for key in ("targets", "target", "output", "response", "answer", "completion", "a"):
        if row.get(key) is not None:
            answer = first_text(row.get(key))
            if answer:
                break
    return question, answer


def configure_hf_env(hf_dir):
    hf_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["HF_HUB_CACHE"] = str(hf_dir / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(hf_dir / "datasets")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def stream_dataset(repo, configs, split, cache_dir, token=None):
    from datasets import load_dataset

    errors = []
    for config in configs:
        try:
            dataset = load_dataset(
                repo,
                name=config,
                split=split,
                streaming=True,
                cache_dir=str(cache_dir),
                token=token,
            )
            return dataset, config
        except Exception as exc:
            errors.append(f"{config!r}: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(errors[-3:]))


def effective_scan_limit(limit, max_scan, multiplier=10):
    return min(max_scan, max(limit * multiplier, 1000))


def normalize_license(value):
    if isinstance(value, list):
        value = next((item for item in value if str(item or "").strip()), "")
    raw = " ".join(str(value or "").split()).strip().lower()
    return LICENSE_ALIASES.get(raw, raw)


def canonicalize_license(value):
    raw = normalize_license(value)
    if raw in KNOWN_LICENSES:
        return raw
    found = _distinct_prose_licenses(raw)
    return next(iter(found)) if len(found) == 1 else raw


def _distinct_prose_licenses(text):
    found = set()
    for license_id, pattern in LICENSE_PROSE_PATTERNS:
        if pattern.search(text):
            found.add(license_id)
    return found


def _prose_license(text):
    # Prefer an explicit "License"/"Licensing" section.  Require a single
    # unambiguous license there so multi-license discussions are not guessed.
    heading = LICENSE_SECTION_HEADING_RE.search(text)
    if heading:
        body = text[heading.end():]
        next_heading = re.search(r"(?m)^#{1,6}\s+", body)
        if next_heading:
            body = body[:next_heading.start()]
        found = _distinct_prose_licenses(body)
        if len(found) == 1:
            return next(iter(found))

    # Fall back to explicit release/license sentences, ignoring negations.
    candidates = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if not sentence.strip() or LICENSE_NEGATION_RE.search(sentence):
            continue
        if not LICENSE_SENTENCE_RE.search(sentence):
            continue
        found = _distinct_prose_licenses(sentence)
        if len(found) == 1:
            candidates.update(found)
    return next(iter(candidates)) if len(candidates) == 1 else ""


def parse_card_license(text):
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                import yaml

                meta = yaml.safe_load(parts[1]) or {}
                if isinstance(meta, dict):
                    yaml_license = canonicalize_license(meta.get("license"))
                    if yaml_license:
                        return yaml_license
            except Exception:
                pass
    match = re.search(r"(?im)^license:\s*([^\n#]+)", text)
    if match:
        raw_value = match.group(1).strip()
        if raw_value and raw_value.lower() not in {"[]", "[ ]", "~", "null"}:
            parsed = canonicalize_license(raw_value)
            if parsed:
                return parsed
    return _prose_license(text)


def verify_dataset_license(source, cache_dir, token=None):
    from huggingface_hub import hf_hub_download

    if source not in SOURCE_REPO_LICENSES:
        raise RuntimeError(f"no expected license registered for {source}")
    repo, expected = SOURCE_REPO_LICENSES[source]
    if expected == "mixed":
        return {
            "repo": repo,
            "license": "mixed (see dataset card)",
            "license_verified": False,
        }
    readme = hf_hub_download(
        repo_id=repo,
        filename="README.md",
        repo_type="dataset",
        cache_dir=str(cache_dir / "hub"),
        token=token,
    )
    card_text = Path(readme).read_text(encoding="utf-8", errors="ignore")
    actual = parse_card_license(card_text)
    license_source = f"{repo}/README.md"
    if actual != normalize_license(expected):
        provenance = SOURCE_LICENSE_PROVENANCE.get(source)
        if provenance is None:
            raise RuntimeError(
                f"license mismatch for {repo}: expected {expected}, "
                f"dataset card says {actual or 'unknown'}"
            )
        evidence_repo, evidence_expected = provenance
        evidence_expected = normalize_license(evidence_expected)
        if evidence_expected != normalize_license(expected):
            raise RuntimeError(
                f"license provenance mismatch for {repo}: expected {expected}, "
                f"evidence declares {evidence_expected}"
            )
        evidence_readme = hf_hub_download(
            repo_id=evidence_repo,
            filename="README.md",
            repo_type="dataset",
            cache_dir=str(cache_dir / "hub"),
            token=token,
        )
        evidence_text = Path(evidence_readme).read_text(encoding="utf-8", errors="ignore")
        if parse_card_license(evidence_text) != evidence_expected:
            raise RuntimeError(
                f"license provenance card {evidence_repo} does not declare "
                f"{evidence_expected}"
            )
        matching_lines = [
            line for line in evidence_text.splitlines() if repo in line
        ]
        if not any(canonicalize_license(line) == evidence_expected for line in matching_lines):
            raise RuntimeError(
                f"license provenance card {evidence_repo} does not explicitly "
                f"license {repo} as {evidence_expected}"
            )
        actual = evidence_expected
        license_source = f"{evidence_repo}/README.md (explicit entry for {repo})"
    return {
        "repo": repo,
        "license": actual,
        "license_verified": True,
        "license_source": license_source,
    }


def load_chat_source(
    repo,
    configs,
    split,
    cache_dir,
    token,
    rng,
    *,
    limit,
    max_scan,
    source,
    language,
    require_exact_two,
    max_system_chars,
    max_chars,
    max_words,
    min_ascii,
    allow_markdown,
    reject_urls,
):
    dataset, config = stream_dataset(repo, configs, split, cache_dir, token)
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = effective_scan_limit(limit, max_scan, 10)
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        pair = extract_chat_pair(row, require_exact_two=require_exact_two, max_system_chars=max_system_chars)
        if pair is None:
            continue
        out = validate_pair(
            pair[0],
            pair[1],
            source,
            language,
            max_chars=max_chars,
            max_words=max_words,
            min_ascii=min_ascii,
            allow_markdown=allow_markdown,
            reject_urls=reject_urls,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    meta = {
        "repo": repo,
        "config": config,
        "split": split,
        "scanned": scanned,
        "accepted": reservoir.seen,
    }
    return reservoir.items, meta


def run_smoltalk(out_dir, raw_dir, cache_dir, limit, rng, token):
    return load_chat_source(
        "HuggingFaceTB/smoltalk",
        [None, "all", "default"],
        "train",
        cache_dir,
        token,
        rng,
        limit=limit,
        max_scan=150000,
        source="smoltalk",
        language="en",
        require_exact_two=False,
        max_system_chars=250,
        max_chars=3000,
        max_words=350,
        min_ascii=0.95,
        allow_markdown=True,
        reject_urls=False,
    )


def run_ultrachat(out_dir, raw_dir, cache_dir, limit, rng, token):
    return load_chat_source(
        "HuggingFaceH4/ultrachat_200k",
        [None, "default"],
        "train_sft",
        cache_dir,
        token,
        rng,
        limit=limit,
        max_scan=80000,
        source="ultrachat",
        language="en",
        require_exact_two=False,
        max_system_chars=250,
        max_chars=2500,
        max_words=300,
        min_ascii=0.95,
        allow_markdown=True,
        reject_urls=False,
    )


def run_tulu3(out_dir, raw_dir, cache_dir, limit, rng, token):
    return load_chat_source(
        "allenai/tulu-3-sft-mixture",
        [None, "default"],
        "train",
        cache_dir,
        token,
        rng,
        limit=limit,
        max_scan=150000,
        source="tulu3",
        language="en",
        require_exact_two=False,
        max_system_chars=250,
        max_chars=2500,
        max_words=300,
        min_ascii=0.95,
        allow_markdown=True,
        reject_urls=False,
    )


def run_openhermes(out_dir, raw_dir, cache_dir, limit, rng, token):
    return load_chat_source(
        "teknium/OpenHermes-2.5",
        [None, "default"],
        "train",
        cache_dir,
        token,
        rng,
        limit=limit,
        max_scan=120000,
        source="openhermes",
        language="en",
        require_exact_two=False,
        max_system_chars=250,
        max_chars=1200,
        max_words=140,
        min_ascii=0.97,
        allow_markdown=False,
        reject_urls=True,
    )


def run_dolly(out_dir, raw_dir, cache_dir, limit, rng, token):
    dataset, config = stream_dataset(
        "databricks/databricks-dolly-15k",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = effective_scan_limit(limit, 20000, 5)
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        instruction = row.get("instruction") or ""
        context = normalize_text(row.get("context") or "")
        response = row.get("response") or ""
        question = instruction
        if context:
            question = f"{instruction}\n\nContext:\n{context}"
        out = validate_pair(
            question,
            response,
            "dolly",
            "en",
            max_chars=2500,
            max_question_chars=1400,
            max_words=300,
            min_ascii=0.95,
            allow_markdown=True,
            reject_urls=False,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "databricks/databricks-dolly-15k",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def load_smol_smoltalk(raw_dir, limit, rng, token):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    local_dir = raw_dir / "smol-smoltalk"
    local_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = [
        local_dir / "data" / "train-00000-of-00004.parquet",
        ROOT / "data" / "lyra2" / "smoltalk" / "data" / "train-00000-of-00004.parquet",
    ]
    path = next((candidate for candidate in cached_paths if candidate.exists()), None)
    if path is None:
        path = hf_hub_download(
            repo_id="HuggingFaceTB/smol-smoltalk",
            filename="data/train-00000-of-00004.parquet",
            repo_type="dataset",
            local_dir=str(local_dir),
            token=token,
        )
    parquet = pq.ParquetFile(path)
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = effective_scan_limit(limit, 150000, 10)
    for batch in parquet.iter_batches(batch_size=1024, columns=["messages"]):
        for messages in batch.column(0).to_pylist():
            scanned += 1
            if scanned > scan_limit:
                break
            pair = extract_chat_pair({"messages": messages}, require_exact_two=False, max_system_chars=0)
            if pair is None:
                continue
            out = validate_pair(
                pair[0],
                pair[1],
                "smol_smoltalk",
                "en",
                max_chars=3000,
                max_words=350,
                min_ascii=0.95,
                allow_markdown=True,
                reject_urls=False,
            )
            if out is None:
                continue
            key = norm_key(out["question"])
            if key in seen:
                continue
            seen.add(key)
            reservoir.add(out)
        if scanned > scan_limit:
            break
    return reservoir.items, {
        "repo": "HuggingFaceTB/smol-smoltalk",
        "config": "data/train-00000-of-00004.parquet",
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def run_smol_smoltalk(out_dir, raw_dir, cache_dir, limit, rng, token):
    return load_smol_smoltalk(raw_dir, limit, rng, token)


def row_language_code(row):
    return str(
        row.get("language_code") or row.get("language") or row.get("lang") or ""
    ).strip().lower()


def is_english(row):
    code = row_language_code(row)
    return code in {"en", "eng", "english"} or code.startswith(("en-", "en_"))


def load_helpsteer2(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "nvidia/HelpSteer2",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    candidates = []
    seen = set()
    scanned = 0
    for row in dataset:
        scanned += 1
        question = first_text(row.get("prompt"))
        answer = first_text(row.get("response"))
        if not question or not answer:
            continue
        try:
            helpfulness = float(row.get("helpfulness") or 0.0)
            correctness = float(row.get("correctness") or 0.0)
            verbosity = float(row.get("verbosity") or 2.0)
        except (TypeError, ValueError):
            continue
        words = word_count(answer)
        if words < 8 or words > 130:
            continue
        if helpfulness < 2.5 or correctness < 2.0:
            continue
        out = validate_pair(
            question,
            answer,
            "helpsteer2",
            "en",
            max_chars=1900,
            max_question_chars=500,
            max_answer_chars=1400,
            max_words=130,
            min_ascii=0.97,
            allow_markdown=True,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        score = helpfulness + 0.75 * correctness - 0.25 * abs(verbosity - 1.5) - 0.01 * words
        out["quality"] = round(score, 4)
        candidates.append(out)
    candidates.sort(key=lambda row: row.get("quality", 0.0), reverse=True)
    picked = candidates[:limit]
    rng.shuffle(picked)
    return picked, {
        "repo": "nvidia/HelpSteer2",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": len(candidates),
    }


def load_tulu_personas(repo, source, cache_dir, token, limit, rng, *,
                       max_words, allow_markdown, max_scan):
    dataset, config = stream_dataset(
        repo,
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = min(max_scan, max(limit * 10, 5000))
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        messages = extract_messages(row)
        if not messages:
            continue
        system_text = " ".join(
            normalize_text(content) for role, content in messages if role == "system"
        ).strip()
        non_system = [(role, content) for role, content in messages if role != "system"]
        if len(non_system) != 2 or non_system[0][0] != "user" or non_system[1][0] != "assistant":
            continue
        if system_text and len(system_text) > 500:
            continue
        question = non_system[0][1]
        if system_text:
            question = f"{system_text}\n\n{question}"
        out = validate_pair(
            question,
            non_system[1][1],
            source,
            "en",
            max_chars=2000,
            max_question_chars=800,
            max_answer_chars=1500,
            max_words=max_words,
            min_ascii=0.95,
            allow_markdown=allow_markdown,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": repo,
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def load_tulu_if(cache_dir, token, limit, rng):
    return load_tulu_personas(
        "allenai/tulu-3-sft-personas-instruction-following",
        "tulu_if",
        cache_dir,
        token,
        limit,
        rng,
        max_words=150,
        allow_markdown=False,
        max_scan=60000,
    )


def load_tulu_math(cache_dir, token, limit, rng):
    return load_tulu_personas(
        "allenai/tulu-3-sft-personas-math-grade",
        "tulu_math",
        cache_dir,
        token,
        limit,
        rng,
        max_words=180,
        allow_markdown=True,
        max_scan=60000,
    )


def load_aya_en(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "CohereForAI/aya_dataset",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = min(260000, max(limit * 35, 20000))
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        if not is_english(row):
            continue
        question, answer = extract_qa_fields(row)
        out = validate_pair(
            question,
            answer,
            "aya_en",
            "en",
            max_chars=1800,
            max_question_chars=700,
            max_answer_chars=1300,
            max_words=150,
            min_ascii=0.95,
            allow_markdown=False,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "CohereForAI/aya_dataset",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def load_slimorca(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "Open-Orca/SlimOrca",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = min(300000, max(limit * 25, 20000))
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        system_prompt = normalize_text(row.get("system_prompt") or "")
        question = row.get("question")
        answer = row.get("response")
        if not question or not answer:
            messages = extract_messages(row)
            if not messages:
                continue
            system_parts = [
                normalize_text(content) for role, content in messages if role == "system"
            ]
            if system_parts:
                system_prompt = " ".join(part for part in system_parts if part)
            non_system = [(role, content) for role, content in messages if role != "system"]
            if (len(non_system) != 2 or non_system[0][0] != "user"
                    or non_system[1][0] != "assistant"):
                continue
            question, answer = non_system[0][1], non_system[1][1]
        if system_prompt:
            lowered = system_prompt.lower()
            if len(system_prompt) > 180:
                continue
            if any(phrase in lowered for phrase in (
                "five year", "step-by-step", "step by step", "long answer",
                "only output", "json", "essay", "poem", "debate",
            )):
                continue
            if not any(phrase in lowered for phrase in (
                "assistant", "help as much", "helpful",
            )):
                continue
        out = validate_pair(
            question,
            answer,
            "slimorca",
            "en",
            max_chars=1800,
            max_question_chars=600,
            max_answer_chars=1300,
            max_words=130,
            min_ascii=0.97,
            allow_markdown=False,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "Open-Orca/SlimOrca",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def load_oasst2(cache_dir, token, limits, rng):
    dataset, config = stream_dataset(
        "OpenAssistant/oasst2",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    messages = {}
    scanned = 0
    for row in dataset:
        scanned += 1
        if scanned > 300000:
            break
        message_id = row.get("message_id")
        if message_id is None:
            continue
        messages[message_id] = {
            "parent": row.get("parent_id"),
            "role": str(row.get("role") or "").strip().lower(),
            "text": row.get("text") or "",
            "lang": str(row.get("lang") or row.get("language") or "").strip().lower(),
            "deleted": truthy(row.get("deleted", False)),
            "review_count": to_int(row.get("review_count")),
        }
    reservoirs = {
        "en": Reservoir(limits["oasst2_en"], rng),
        "sr": Reservoir(max(1, limits.get("oasst2_sr", 0)), rng),
    }
    seen = {"en": set(), "sr": set()}
    for message in messages.values():
        if message["deleted"] or message["role"] != "assistant":
            continue
        parent = messages.get(message["parent"])
        if not parent or parent["deleted"] or parent["role"] != "prompter":
            continue
        lang = message["lang"] or parent["lang"]
        if lang.startswith("en"):
            language = "en"
            min_ascii = 0.95
            min_review = 1
        elif lang.startswith("sr"):
            language = "sr"
            min_ascii = 0.88
            min_review = 0
        else:
            continue
        if message["review_count"] < min_review:
            continue
        out = validate_pair(
            parent["text"],
            message["text"],
            f"oasst2_{language}",
            language,
            max_chars=2500,
            max_words=300,
            min_ascii=min_ascii,
            allow_markdown=True,
            reject_urls=False,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen[language]:
            continue
        seen[language].add(key)
        reservoirs[language].add(out)
    meta = {
        "repo": "OpenAssistant/oasst2",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted_en": reservoirs["en"].seen,
        "accepted_sr": reservoirs["sr"].seen,
    }
    return reservoirs["en"].items, reservoirs["sr"].items, meta


def load_triviaqa(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "mandarjoshi/trivia_qa",
        ["rc.nocontext", "unfiltered.nocontext", "rc"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = effective_scan_limit(limit, 80000, 10)
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        question = row.get("question") or ""
        answer_field = row.get("answer")
        if isinstance(answer_field, dict):
            answer = first_text(answer_field.get("value")) or first_text(answer_field.get("normalized_value"))
            if not answer:
                answer = first_text(answer_field.get("aliases"))
        else:
            answer = first_text(answer_field)
        answer = ensure_period(normalize_text(answer))
        out = validate_pair(
            question,
            answer,
            "triviaqa",
            "en",
            max_chars=500,
            max_question_chars=350,
            max_answer_chars=120,
            max_words=40,
            min_ascii=0.85,
            allow_markdown=False,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "mandarjoshi/trivia_qa",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def load_nq_open(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "google-research-datasets/nq_open",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = effective_scan_limit(limit, 120000, 10)
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        question = row.get("question") or ""
        answer = ensure_period(normalize_text(first_text(row.get("answer"))))
        out = validate_pair(
            question,
            answer,
            "nq_open",
            "en",
            max_chars=500,
            max_question_chars=350,
            max_answer_chars=120,
            max_words=40,
            min_ascii=0.85,
            allow_markdown=False,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "google-research-datasets/nq_open",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def is_serbian(row):
    code = str(row.get("language_code") or row.get("lang") or row.get("language") or "").strip().lower()
    name = str(row.get("language_name") or "").strip().lower()
    return code.startswith("sr") or "serbian" in name or "srpski" in name


def load_aya_dataset(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "CohereForAI/aya_dataset",
        [None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = min(250000, max(limit * 50, 10000))
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        if not is_serbian(row):
            continue
        question, answer = extract_qa_fields(row)
        out = validate_pair(
            question,
            answer,
            "aya_sr",
            "sr",
            max_chars=2500,
            max_words=300,
            min_ascii=0.88,
            allow_markdown=True,
            reject_urls=False,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "CohereForAI/aya_dataset",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def load_aya_collection(cache_dir, token, limit, rng):
    dataset, config = stream_dataset(
        "CohereForAI/aya_collection",
        ["aya_dataset", None, "default"],
        "train",
        cache_dir,
        token,
    )
    reservoir = Reservoir(limit, rng)
    seen = set()
    scanned = 0
    scan_limit = effective_scan_limit(limit, 100000, 20)
    for row in dataset:
        scanned += 1
        if scanned > scan_limit:
            break
        if not is_serbian(row):
            continue
        question, answer = extract_qa_fields(row)
        out = validate_pair(
            question,
            answer,
            "aya_collection_sr",
            "sr",
            max_chars=1800,
            max_words=150,
            min_ascii=0.88,
            allow_markdown=False,
            reject_urls=True,
        )
        if out is None:
            continue
        key = norm_key(out["question"])
        if key in seen:
            continue
        seen.add(key)
        reservoir.add(out)
    return reservoir.items, {
        "repo": "CohereForAI/aya_collection",
        "config": config,
        "split": "train",
        "scanned": scanned,
        "accepted": reservoir.seen,
    }


def curated_core_rows():
    pairs = [
        ("en", "hi", "Hi! How can I help you today?"),
        ("en", "Hi, how are you?", "Hi! I'm doing well, thanks for asking. How are you?"),
        ("en", "hi how are you?", "Hi! I'm doing well, thanks for asking. How are you?"),
        ("en", "hello", "Hello! How can I help you today?"),
        ("en", "how are you?", "I'm doing well, thanks for asking. How are you?"),
        ("en", "who are you?", "I'm Lyra, an AI assistant. I can help answer questions and explain things."),
        ("en", "what can you do?", "I can answer questions, explain ideas, help with writing and math, and have a conversation in English or Serbian."),
        ("en", "What is france capital?", "The capital of France is Paris."),
        ("en", "What is the capital of France?", "The capital of France is Paris."),
        ("en", "What is France's capital?", "The capital of France is Paris."),
        ("en", "What is the capital of Serbia?", "The capital of Serbia is Belgrade."),
        ("en", "What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("en", "What is the capital of Germany?", "The capital of Germany is Berlin."),
        ("en", "What is the capital of the United States?", "The capital of the United States is Washington, D.C."),
        ("en", "When did Youtube started", "YouTube was founded on February 14, 2005, and launched publicly on December 15, 2005. Google acquired it in October 2006."),
        ("en", "When did YouTube start?", "YouTube was founded on February 14, 2005, and launched publicly on December 15, 2005. Google acquired it in October 2006."),
        ("en", "When was YouTube founded?", "YouTube was founded on February 14, 2005."),
        ("en", "When was Google founded?", "Google was founded on September 4, 1998."),
        ("en", "What is the largest planet in the solar system?", "Jupiter is the largest planet in the solar system."),
        ("en", "What is the boiling point of water at sea level?", "Water boils at 100 °C (212 °F) at sea level."),
        ("en", "What is 2 + 2?", "2 + 2 = 4."),
        ("en", "thanks", "You're welcome!"),
        ("en", "thank you", "You're welcome! Let me know if you need anything else."),
        ("en", "bye", "Goodbye! Have a great day."),
        ("sr", "zdravo", "Zdravo! Kako mogu da pomognem?"),
        ("sr", "Zdravo, kako si?", "Zdravo! Dobro sam, hvala što pitaš. Kako si ti?"),
        ("sr", "Zdravo! Kako si?", "Zdravo! Dobro sam, hvala što pitaš. Kako si ti?"),
        ("sr", "Kako si?", "Dobro sam, hvala što pitaš. Kako si ti?"),
        ("sr", "Ko si ti?", "Ja sam Lyra, AI asistent. Mogu da odgovaram na pitanja i objašnjavam stvari."),
        ("sr", "Šta možeš da radiš?", "Mogu da odgovaram na pitanja, objašnjavam ideje, pomažem sa pisanjem i matematikom i razgovaram na engleskom i srpskom."),
        ("sr", "Koji je glavni grad Francuske?", "Glavni grad Francuske je Pariz."),
        ("sr", "Koji je glavni grad Srbije?", "Glavni grad Srbije je Beograd."),
        ("sr", "Koji je glavni grad Japana?", "Glavni grad Japana je Tokio."),
        ("sr", "Koji je glavni grad Nemačke?", "Glavni grad Nemačke je Berlin."),
        ("sr", "Koji je glavni grad Sjedinjenih Američkih Država?", "Glavni grad Sjedinjenih Američkih Država je Vašington."),
        ("sr", "Kada je Jutjub nastao?", "Jutjub je osnovan 14. februara 2005, a javno je pokrenut 15. decembra 2005. Google ga je kupio 2006."),
        ("sr", "Kada je YouTube osnovan?", "YouTube je osnovan 14. februara 2005. godine."),
        ("sr", "Kada je Jutjub počeo?", "Jutjub je osnovan 14. februara 2005, a javno je pokrenut 15. decembra 2005."),
        ("sr", "Kada je Google osnovan?", "Google je osnovan 4. septembra 1998. godine."),
        ("sr", "Koja je najveća planeta u Sunčevom sistemu?", "Jupiter je najveća planeta u Sunčevom sistemu."),
        ("sr", "Na kojoj temperaturi ključa voda na nivou mora?", "Voda ključa na 100 °C (212 °F) na nivou mora."),
        ("sr", "Koliko je 2 + 2?", "2 + 2 = 4."),
        ("sr", "Hvala", "Nema na čemu!"),
        ("sr", "Hvala ti", "Nema na čemu! Javi se ako ti još nešto treba."),
        ("sr", "Doviđenja", "Doviđenja! Lep dan ti želim."),
    ]
    rows = []
    seen = set()
    for language, question, answer in pairs:
        question = normalize_text(question)
        answer = normalize_text(answer)
        if language == "sr":
            question = normalize_text(question.translate(CYR2LAT))
            answer = normalize_text(answer.translate(CYR2LAT))
        key = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
        if key in seen:
            continue
        seen.add(key)
        rows.append(make_row(question, answer, "curated_core", language))
    return rows


def load_world_knowledge(path):
    rows = []
    seen = set()
    domains = Counter()
    word_counts = []
    bad_lines = 0
    duplicates = 0
    clean_endings = 0
    em_dashes = 0
    headings = 0
    for line in open(path, encoding="utf-8"):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        question = normalize_text(raw.get("q", ""))
        answer_raw = raw.get("a", "")
        if isinstance(answer_raw, str):
            em_dashes += answer_raw.count("\u2014")
        answer = normalize_text(answer_raw)
        if not question or not answer:
            continue
        key = norm_key(question)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        if CJK_RE.search(question + answer) or "\ufffd" in question + answer:
            continue
        if word_count(answer) > 260:
            continue
        if TERMINAL_RE.search(answer):
            clean_endings += 1
        if HEADING_RE.search(answer):
            headings += 1
        word_counts.append(word_count(answer))
        domain = raw.get("domain")
        if domain:
            domains[domain] += 1
        rows.append(make_row(question, answer, "world_knowledge", "en", domain=domain))
    stats = {
        "kept": True,
        "rows": len(rows),
        "bad_lines": bad_lines,
        "duplicates": duplicates,
        "clean_endings": clean_endings,
        "avg_words": round(statistics.mean(word_counts), 1) if word_counts else 0,
        "median_words": statistics.median(word_counts) if word_counts else 0,
        "headings": headings,
        "em_dashes_normalized": em_dashes,
        "domains": dict(domains),
    }
    return rows, stats


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp, path)


def file_row_count(path):
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def add_manifest_source(manifest, out_dir, name, path, language, limit, status, meta=None):
    entry = {
        "file": str(path.relative_to(out_dir)),
        "language": language,
        "limit": limit,
        "rows": file_row_count(path),
        "status": status,
    }
    if meta:
        entry.update(meta)
    manifest["sources"][name] = entry


def combine_all(out_dir, seed, manifest):
    rows = []
    seen = set()
    per_source = {}
    for name in SOURCE_ORDER:
        path = out_dir / SOURCE_FILES[name]
        if not path.exists():
            continue
        count = 0
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                question = row.get("question", "")
                key = norm_key(question)
                if not key or key in seen:
                    continue
                seen.add(key)
                rows.append(row)
                count += 1
        per_source[name] = count
    random.Random(seed).shuffle(rows)
    write_jsonl(out_dir / "all.jsonl", rows)
    manifest["all"] = {
        "file": "all.jsonl",
        "rows": len(rows),
        "per_source": per_source,
    }
    return len(rows)


def select_sources(raw):
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names or names == ["all"]:
        return set(SOURCE_ORDER)
    selected = set()
    for name in names:
        if name in {"oasst2", "oasst2_both"}:
            selected.add("oasst2_en")
        elif name in SOURCE_ORDER:
            selected.add(name)
        else:
            raise SystemExit(f"unknown source {name!r}; choose from {', '.join(SOURCE_ORDER)}")
    return selected


def main():
    parser = argparse.ArgumentParser(description="Download and curate Lyra-2 SPAN SFT data")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--sources", default="all", help="comma-separated source names or all")
    parser.add_argument("--local-only", action="store_true", help="build curated_core, serbian_core and world_knowledge offline, then combine cached sources")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply per-source row limits")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--token", default=None, help="Hugging Face token; defaults to HF_TOKEN")
    parser.add_argument("--force", action="store_true", help="rebuild sources even when output exists")
    parser.add_argument("--no-combine", action="store_true", help="skip all.jsonl")
    parser.add_argument("--allow-failures", action="store_true", help="exit 0 even if a download fails")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    cache_dir = out_dir / ".hf"
    configure_hf_env(cache_dir)
    rng = random.Random(args.seed)
    selected = {"curated_core", "serbian_core", "world_knowledge"} if args.local_only else select_sources(args.sources)
    limits = {name: max(1, int(value * args.scale)) for name, value in DEFAULT_LIMITS.items()}
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "out_dir": str(out_dir),
        "seed": args.seed,
        "scale": args.scale,
        "sources": {},
        "failures": [],
    }

    if "curated_core" in selected:
        rows = curated_core_rows()
        path = out_dir / SOURCE_FILES["curated_core"]
        write_jsonl(path, rows)
        add_manifest_source(manifest, out_dir, "curated_core", path, "en+sr", len(rows), "ok",
                            {"license": "project-original"})
        print(f"[curated_core] wrote {len(rows):,} rows -> {path}")

    if "serbian_core" in selected:
        path = out_dir / SOURCE_FILES["serbian_core"]
        target = limits["serbian_core"]
        if not args.force and path.exists() and file_row_count(path) == target:
            add_manifest_source(manifest, out_dir, "serbian_core", path, "sr", target, "cached",
                                {"license": "project-original"})
            print(f"[serbian_core] cached ({target:,} rows)")
        else:
            try:
                from serbian_sft import build_rows, corpus_stats, validate_rows, write_corpus
                rows = build_rows(seed=args.seed, target=target)
                validate_rows(rows, target=target)
                write_corpus(rows, path)
                stats = corpus_stats(rows)
                meta = {
                    "categories": stats["categories"],
                    "avg_question_words": stats["avg_question_words"],
                    "avg_answer_words": stats["avg_answer_words"],
                    "unique_questions": stats["unique_questions"],
                    "license": "project-original",
                }
                add_manifest_source(manifest, out_dir, "serbian_core", path, "sr", target, "ok", meta)
                print(f"[serbian_core] wrote {len(rows):,} rows -> {path}")
            except Exception as exc:
                manifest["failures"].append({"source": "serbian_core", "error": f"{type(exc).__name__}: {exc}"})
                print(f"[serbian_core] FAILED: {exc}", file=sys.stderr)

    if "world_knowledge" in selected:
        try:
            rows, stats = load_world_knowledge(WORLD_KNOWLEDGE_PATH)
            path = out_dir / SOURCE_FILES["world_knowledge"]
            write_jsonl(path, rows)
            stats["license"] = "project-original"
            add_manifest_source(manifest, out_dir, "world_knowledge", path, "en", len(rows), "ok", stats)
            print(f"[world_knowledge] kept {len(rows):,} rows, avg {stats['avg_words']} words -> {path}")
        except Exception as exc:
            manifest["failures"].append({"source": "world_knowledge", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[world_knowledge] FAILED: {exc}", file=sys.stderr)

    if "oasst2_en" in selected:
        en_path = out_dir / SOURCE_FILES["oasst2_en"]
        sr_path = out_dir / SOURCE_FILES["oasst2_sr"]
        if not args.force and en_path.exists():
            add_manifest_source(
                manifest, out_dir, "oasst2_en", en_path, "en", limits["oasst2_en"], "cached",
                {"repo": "OpenAssistant/oasst2", "license": "apache-2.0", "license_verified": True},
            )
            print("[oasst2] cached; use --force to rebuild")
        else:
            try:
                license_meta = verify_dataset_license("oasst2_en", cache_dir, args.token)
                print("[oasst2] streaming OpenAssistant/oasst2 ...")
                en_rows, sr_rows, meta = load_oasst2(cache_dir, args.token, limits, rng)
                meta.update(license_meta)
                write_jsonl(en_path, en_rows)
                write_jsonl(sr_path, sr_rows)
                add_manifest_source(
                    manifest, out_dir, "oasst2_en", en_path, "en", limits["oasst2_en"], "ok", meta)
                print(f"[oasst2] wrote {len(en_rows):,} en, {len(sr_rows):,} sr")
            except Exception as exc:
                manifest["failures"].append({"source": "oasst2_en", "error": f"{type(exc).__name__}: {exc}"})
                print(f"[oasst2] FAILED: {exc}", file=sys.stderr)

    runners = {
        "smol_smoltalk": ("en", False, run_smol_smoltalk),
        "smoltalk": ("en", False, run_smoltalk),
        "ultrachat": ("en", False, run_ultrachat),
        "dolly": ("en", False, run_dolly),
        "nq_open": ("en", True, load_nq_open),
        "helpsteer2": ("en", True, load_helpsteer2),
        "tulu_if": ("en", True, load_tulu_if),
        "aya_en": ("en", True, load_aya_en),
        "tulu_math": ("en", True, load_tulu_math),
        "slimorca": ("en", True, load_slimorca),
    }
    for name, (language, direct, runner) in runners.items():
        if name not in selected:
            continue
        path = out_dir / SOURCE_FILES[name]
        if path.exists() and not args.force:
            repo, expected = SOURCE_REPO_LICENSES.get(name, ("", "project-original"))
            cached_meta = {"repo": repo, "license": expected,
                           "license_verified": expected not in {"", "mixed"}}
            add_manifest_source(manifest, out_dir, name, path, language, limits[name], "cached",
                                cached_meta)
            print(f"[{name}] cached ({file_row_count(path):,} rows)")
            continue
        try:
            license_meta = verify_dataset_license(name, cache_dir, args.token)
            print(f"[{name}] streaming ...")
            if direct:
                rows, meta = runner(cache_dir, args.token, limits[name], rng)
            else:
                rows, meta = runner(out_dir, raw_dir, cache_dir, limits[name], rng, args.token)
            meta = dict(meta)
            meta.update(license_meta)
            write_jsonl(path, rows)
            add_manifest_source(manifest, out_dir, name, path, language, limits[name], "ok", meta)
            print(f"[{name}] wrote {len(rows):,} rows -> {path}")
        except Exception as exc:
            manifest["failures"].append({"source": name, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{name}] FAILED: {exc}", file=sys.stderr)

    if args.local_only:
        for name in SOURCE_ORDER:
            if name in manifest["sources"]:
                continue
            path = out_dir / SOURCE_FILES[name]
            if not path.exists():
                continue
            if name in {"oasst2_sr", "aya_sr", "aya_collection_sr", "serbian_core"}:
                language = "sr"
            elif name == "curated_core":
                language = "en+sr"
            else:
                language = "en"
            repo, expected = SOURCE_REPO_LICENSES.get(name, ("", "project-original"))
            cached_meta = {"repo": repo, "license": expected,
                           "license_verified": expected not in {"", "mixed"}}
            add_manifest_source(manifest, out_dir, name, path, language,
                                limits.get(name, 0), "cached", cached_meta)

    if not args.no_combine:
        total = combine_all(out_dir, args.seed, manifest)
        print(f"[all] wrote {total:,} deduplicated rows -> {out_dir / 'all.jsonl'}")

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"\nsummary: {len(manifest['sources'])} sources, {len(manifest['failures'])} failures")
    for name in SOURCE_ORDER:
        entry = manifest["sources"].get(name)
        if entry:
            print(f"  {name:24s} {entry['rows']:>7,} rows  {entry['status']}")
    if manifest["failures"]:
        print("failures:", file=sys.stderr)
        for failure in manifest["failures"]:
            print(f"  {failure['source']}: {failure['error']}", file=sys.stderr)
        if not args.allow_failures:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
