from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tokenizer_v2 import TokenCounter, clean_lines, split_long

# Manually audited exclusions (e.g. cell-cultured meat review in v1.0)
MANUAL_EXCLUDE_DOIS = {
    "10.1111-1750-3841.70060",
}

# Detect the 52 verified material-science reviews inside cleaned/full_cleaned.jsonl
V1_REVIEW_TITLE_RE = re.compile(
    r"\b(?:review|mini[- ]?review|overview|perspective|state[- ]of[- ]the[- ]art|roadmap|"
    r"recent advances|current status|progress in|trends in|challenges and (?:opportunities|prospects|perspectives))\b",
    re.I,
)

SKIP_SECTION_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:\d+(?:\.\d+)*\.?\s*)?"
    r"(?:references|bibliography|acknowledg(?:e)?ments?|funding|author\s+contributions?|"
    r"competing\s+interests?|conflict(?:s)?\s+of\s+interest(?:s)?|declaration\s+of|"
    r"data\s+availability|ethics(?:\s+statement|\s+approval)?|consent|supplementary|"
    r"abbreviations?|nomenclature|publisher'?s\s+note|open\s+access|institutional\s+review\s+board)\b",
    re.I,
)

PROSE_ONLY_SEC_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:\d+(?:\.\d+)*\.?\s*)?"
    r"(?:introduction|background|materials?\s+and\s+reagents?|chemicals?\s+and\s+materials?|"
    r"statistical\s+analysis|characterization\s+methods?)\b",
    re.I,
)

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")


def norm_doi(doi: Optional[str]) -> str:
    if not doi:
        return ""
    return (
        doi.strip()
        .lower()
        .replace("https://doi.org/", "")
        .replace("http://doi.org/", "")
        .replace("/", "-")
    )


def norm_title(title: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", (title or "").lower())[:120]


def split_into_atomic_blocks(text: str) -> List[str]:
    """Split text into paragraphs while keeping multi-line Markdown tables intact as single atomic blocks."""
    lines = text.splitlines()
    blocks: List[str] = []
    buf: List[str] = []
    in_table = False

    def _flush() -> None:
        nonlocal buf
        if buf:
            blk = "\n".join(buf).strip()
            if blk:
                blocks.append(blk)
            buf = []

    for ln in lines:
        s = ln.strip()
        is_table_line = s.startswith("|") and s.endswith("|") and s.count("|") >= 2
        if is_table_line:
            if not in_table and buf:
                # Keep bold table caption attached to the table if immediately preceding
                if len(buf) == 1 and buf[0].startswith("**Table"):
                    pass
                else:
                    _flush()
            in_table = True
            buf.append(ln)
        else:
            if in_table:
                _flush()
                in_table = False
            if not s:
                _flush()
            else:
                buf.append(ln)
    _flush()
    return blocks


def chunk_document_sections(
    text: str,
    tc: TokenCounter,
    target_min: int = 900,
    target_max: int = 1350,
) -> List[Dict[str, Any]]:
    """Parse Markdown sections and assemble 900-1,350 token logical chunks without splitting tables."""
    text = clean_lines(text).strip()
    lines = text.splitlines()

    # Group into logical sections by headings (#, ##, ###)
    sections: List[Tuple[str, str]] = []
    cur_heading = "Overview"
    cur_lines: List[str] = []
    skip_current = False

    for ln in lines:
        s = ln.strip()
        if re.match(r"^#{1,3}\s+\S", s):
            if cur_lines and not skip_current:
                body = "\n".join(cur_lines).strip()
                if body:
                    sections.append((cur_heading, body))
            cur_heading = re.sub(r"^#{1,3}\s+", "", s).strip()
            skip_current = bool(SKIP_SECTION_RE.match(s))
            cur_lines = [ln] if not skip_current else []
        else:
            if not skip_current:
                cur_lines.append(ln)
    if cur_lines and not skip_current:
        body = "\n".join(cur_lines).strip()
        if body:
            sections.append((cur_heading, body))

    # Merge short consecutive sections & split oversized sections on atomic paragraph/table boundaries
    raw_chunks: List[Dict[str, Any]] = []
    buf_headings: List[str] = []
    buf_blocks: List[str] = []
    buf_toks = 0

    def _emit_buf() -> None:
        nonlocal buf_headings, buf_blocks, buf_toks
        if not buf_blocks:
            return
        chunk_text = "\n\n".join(buf_blocks).strip()
        toks = tc.count(chunk_text)
        if not chunk_text:
            buf_headings, buf_blocks, buf_toks = [], [], 0
            return
        has_tbl = bool(re.search(r"\n\|[^\n]+\|\n\|[\s:\-\|]+\|", chunk_text))
        sec_label = " / ".join(dict.fromkeys(h for h in buf_headings if h))[:160]
        raw_chunks.append(
            {
                "section_title": sec_label or "Body",
                "text": chunk_text,
                "est_tokens": toks,
                "has_table": has_tbl,
            }
        )
        buf_headings, buf_blocks, buf_toks = [], [], 0

    for sec_title, sec_body in sections:
        sec_toks = tc.count(sec_body)
        if sec_toks <= target_max:
            if buf_toks > 0 and (
                tc.count("\n\n".join(buf_blocks + [sec_body])) > target_max
            ):
                _emit_buf()
            buf_headings.append(sec_title)
            buf_blocks.append(sec_body)
            buf_toks += sec_toks
            if buf_toks >= target_min:
                _emit_buf()
        else:
            # Oversized section: flush previous buffer, then split on atomic blocks
            if buf_toks >= int(target_min * 0.65):
                _emit_buf()
            blocks = split_into_atomic_blocks(sec_body)
            for blk in (
                piece for block in blocks for piece in split_long(block, tc, target_max)
            ):
                bt = tc.count(blk)
                if buf_toks > 0 and (
                    tc.count("\n\n".join(buf_blocks + [blk])) > target_max
                ):
                    _emit_buf()
                if not buf_headings or buf_headings[-1] != sec_title:
                    buf_headings.append(sec_title)
                buf_blocks.append(blk)
                buf_toks += bt
                if buf_toks >= target_max:
                    _emit_buf()
    _emit_buf()

    # If the final chunk is tiny (<350 tok) and there is a preceding chunk, merge it backward if <=1450 tok
    if len(raw_chunks) >= 2 and raw_chunks[-1]["est_tokens"] < 350:
        combined = raw_chunks[-2]["text"] + "\n\n" + raw_chunks[-1]["text"]
        ctoks = tc.count(combined)
        if ctoks <= 1450:
            raw_chunks[-2]["text"] = combined
            raw_chunks[-2]["est_tokens"] = ctoks
            raw_chunks[-2]["has_table"] = (
                raw_chunks[-2]["has_table"] or raw_chunks[-1]["has_table"]
            )
            raw_chunks.pop()

    if any(c["est_tokens"] > 1450 for c in raw_chunks):
        raise ValueError("Chunk overflow")
    return raw_chunks


import sys
import random

orig = split_long
if __name__ == "__main__":
    o = Path(sys.argv[3])
    (o / "source").mkdir(parents=True)
    blocked = {norm_doi(z.strip()) for z in open(sys.argv[2])} | MANUAL_EXCLUDE_DOIS
    docs = []
    seen = set()
    for line in open(sys.argv[1]):
        d = json.loads(line)
        key = norm_doi(d["doi"])
        if not key or key in blocked or key in seen:
            continue
        seen.add(key)
        d.setdefault("doc_id", d["domain"] + "::" + key)
        d.setdefault("is_review", False)
        docs.append(d)
    random.Random(614).shuffle(docs)
    tc = TokenCounter()
    chunk = chunk_document_sections

    def split(t, c, l):
        try:
            return list(orig(t, c, l))
        except ValueError:
            flagged.append(len(t))
            out = []
            while c.count(t) > l:
                a, b = 1, min(len(t), l * 12)
                while b - a > 1:
                    mid = (a + b) // 2
                    if c.count(t[:mid]) <= l:
                        a = mid
                    else:
                        b = mid
                cut = max(t.rfind(z, a // 2, a) + 1 for z in ["\n", "|", " ", ","]) or a
                out.append(t[:cut])
                t = t[cut:]
            if t:
                out.append(t)
            return out

    chunk.__globals__["split_long"] = split
    with open(o / "source/docs.jsonl", "w") as f:
        for j, d in enumerate(docs, 1):
            flagged = []
            a = chunk(d["text"], tc)
            if not a:
                print("empty", d["doi"], flush=True)
                continue
            rows = [
                dict(
                    {
                        k: d.get(k)
                        for k in [
                            "doi",
                            "doc_id",
                            "title",
                            "domain",
                            "source",
                            "is_review",
                            "elm_tier",
                            "review_weight",
                        ]
                    },
                    **x,
                    chunk_id=d["doc_id"] + f"::c{i:02}",
                    chunk_index=i,
                    num_chunks_in_paper=len(a),
                    qa_quota=0,
                    task_cards=[],
                    chunk_role="prose_buffer",
                )
                for i, x in enumerate(a, 1)
            ]
            print(json.dumps(rows, ensure_ascii=False), file=f, flush=True)
            if flagged:
                print("split", d["doi"], flagged, flush=True)
    (o / "ready").touch()
