from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Iterable


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'-]*")


def clean_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def split_sentences(text: str) -> list[str]:
    pieces = [piece.strip() for piece in SENTENCE_RE.split(text) if piece.strip()]
    return pieces or ([text.strip()] if text.strip() else [])


def line_is_heading(line: str) -> bool:
    stripped = line.strip().strip("#").strip()
    if not stripped or len(stripped) > 90:
        return False
    if stripped.endswith((".", ",", ";", ":")):
        return False
    words = WORD_RE.findall(stripped)
    if not words or len(words) > 9:
        return False
    title_like = sum(1 for word in words if word[:1].isupper())
    known = {
        "introduction",
        "overview",
        "objectives",
        "methodology",
        "timeline",
        "risks",
        "risks and open questions",
        "open questions",
        "user personas",
        "conclusion",
        "summary",
        "background",
        "results",
        "discussion",
        "recommendations",
    }
    lowered = stripped.lower()
    return lowered in known or title_like >= max(1, len(words) - 1)


def keyword_candidates(text: str, limit: int = 8) -> list[str]:
    stop = {
        "the",
        "and",
        "for",
        "that",
        "with",
        "from",
        "this",
        "are",
        "was",
        "were",
        "into",
        "will",
        "have",
        "has",
        "not",
        "you",
        "your",
        "their",
    }
    counts = Counter(word.lower() for word in WORD_RE.findall(text) if len(word) > 3 and word.lower() not in stop)
    return [word for word, _ in counts.most_common(limit)]


def entity_candidates(text: str, limit: int = 8) -> list[str]:
    matches = re.findall(r"\b(?:[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,3})\b", text)
    seen: set[str] = set()
    entities: list[str] = []
    for match in matches:
        if match.lower() in {"the", "this", "introduction"}:
            continue
        if match not in seen:
            seen.add(match)
            entities.append(match)
        if len(entities) >= limit:
            break
    return entities


def stable_id(*parts: str) -> str:
    digest = hashlib.sha1("::".join(parts).encode("utf-8", errors="ignore")).hexdigest()[:12]
    return digest


def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    va = list(a)
    vb = list(b)
    if not va or not vb:
        return 0.0
    dot = sum(x * y for x, y in zip(va, vb))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)

