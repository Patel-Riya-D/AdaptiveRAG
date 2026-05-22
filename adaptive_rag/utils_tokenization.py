from __future__ import annotations

import re


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_tokens(text: str) -> int:
    return len(TOKEN_RE.findall(text or ""))


def split_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text or "")


def join_tokens(tokens: list[str]) -> str:
    text = " ".join(tokens)
    return (
        text.replace(" ,", ",")
        .replace(" .", ".")
        .replace(" ;", ";")
        .replace(" :", ":")
        .replace(" )", ")")
        .replace("( ", "(")
    )

