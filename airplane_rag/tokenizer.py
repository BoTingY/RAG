from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[A-Za-z0-9_./+-]+|[\u4e00-\u9fff]")

STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "在",
    "是",
    "为",
    "对",
    "中",
    "其",
    "该",
    "等",
    "this",
    "that",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
}


def tokenize(text: str) -> list[str]:
    tokens = [m.group(0).lower() for m in TOKEN_RE.finditer(text)]
    return [t for t in tokens if t and t not in STOPWORDS]

