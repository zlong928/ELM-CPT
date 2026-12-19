"""Pinned training tokenizer. Never estimate or truncate."""

from pathlib import Path
from hashlib import sha256
from tokenizers import Tokenizer
import re
from functools import lru_cache

import os

TOKENIZER_JSON = Path(os.environ.get("TOKENIZER_JSON", "tokenizer.json"))
SHA = "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"
LIMIT = 4080


class TokenCounter:
    mode = "Qwen3.5-9B-Base:" + SHA

    def __init__(self):
        raw = TOKENIZER_JSON.read_bytes()
        if sha256(raw).hexdigest() != SHA:
            raise ValueError("Qwen3.5 tokenizer checksum mismatch")
        self.tok = Tokenizer.from_str(raw.decode())
        if self.tok.truncation or self.tok.padding:
            raise ValueError("Truncation/padding forbidden")

    def count(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=1)
def counter():
    return TokenCounter()


def mcq(q, a):
    if len(re.findall(r"\bOptions\s*:", q, re.I)) != 1 or re.findall(
        r"\b([A-D])\)", q
    ) != list("ABCD"):
        raise ValueError("ambiguous options")
    stem, sep, rest = q.partition("Options:")
    parts = re.split(r"(?:^|\s+)[ABCD]\)\s*", rest.strip())
    opts = [x.strip() for x in parts[1:]]
    if (
        not stem.strip()
        or not sep
        or parts[0]
        or len(opts) != 4
        or not all(opts)
        or len({x.casefold() for x in opts}) != 4
    ):
        raise ValueError("invalid options")
    ans = re.search(r"Answer:\s*([A-D])\s*$", a)
    if not ans or len(re.findall(r"\bAnswer\s*:", a, re.I)) != 1:
        raise ValueError("invalid answer")
    return dict(
        stem=stem.strip(),
        options=dict(zip("ABCD", opts)),
        correct_option=ans[1],
        rationale=a[: ans.start()].strip(),
    )


def clean_lines(text):
    # Only remove unambiguous publisher counters and entirely empty pipe rows.
    return "\n".join(
        line
        for line in text.splitlines()
        if not re.fullmatch(
            r"\s*\|(?:[ |\t]*\||\s*Number of (?:Figures|Tables|Supplementary Materials)(?: in article)?\s*\|\s*\d+\s*\|)\s*",
            line,
            re.I,
        )
    )


def split_long(block, tc, limit):
    if tc.count(block) <= limit:
        yield block
        return
    buf = ""
    header = ""
    lines = block.splitlines()
    if (
        len(lines) > 2
        and lines[0].startswith("|")
        and re.fullmatch(r"[ |:-]+", lines[1])
    ):
        header = "\n".join(lines[:2])
        buf = header
        lines = lines[2:]
    for line in lines:
        for piece in (
            [line]
            if line.lstrip().startswith("|")
            else re.split(r"(?<=[.!?])\s+(?=[A-Z])", line)
        ):
            if tc.count(buf + "\n" + piece) > limit and buf and buf != header:
                yield buf
                buf = header
            buf = (buf + "\n" + piece).strip()
            if tc.count(buf) > 1450:
                raise ValueError(
                    "Indivisible sentence/table row exceeds budget; review source"
                )
    if buf:
        yield buf
