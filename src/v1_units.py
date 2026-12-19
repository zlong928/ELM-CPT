from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Set

import tokenizers


import sys

OUT_DIR = Path(sys.argv[1])
FULL_CLEANED_PATH = OUT_DIR / "full_cleaned.jsonl"
FLAGGED_PATH = OUT_DIR / "qwen_judge_flagged.jsonl"
SYNTH_CACHE_PATH = OUT_DIR / "raw_lmops_cache.jsonl"
TOKENIZER_JSON = Path(sys.argv[2])


def load_excluded_dois():
    return {d.strip() for d in open(sys.argv[3])}, set()


TOK = tokenizers.Tokenizer.from_file(str(TOKENIZER_JSON))
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
EOS_SEP = "\n<|endoftext|>\n"

POST_TAIL_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:[0-9]{1,2}\.?\s+)?"
    r"(?:Data\s+Availability|Declaration\s+of\s+Competing\s+Interest|Competing\s+Interests?|"
    r"Conflict(?:s)?\s+of\s+Interest(?:s)?|Acknowledg(?:e)?ments?|Funding|Author\s+Contributions?|"
    r"Ethics\s+(?:Statement|Approval)|References|Bibliography|Supplementary\s+(?:Materials?|Information))"
    r"\b.*$",
    re.I,
)
POST_WATERMARK_RE = re.compile(
    r"^(?:Accepted\s+Article|This\s+article\s+is\s+protected\s+by\s+copyright.*|www\.[a-z0-9.-]+\.(?:com|org|net)\b.*)$",
    re.I,
)


def post_polish_body(text: str) -> str:
    """Apply final surgical cleanup for bold-split MinerU tail headings, Wiley watermarks, and review author banners."""
    lines = text.splitlines()
    # 1. Cut any bold-split tail headings in the latter 40% of the doc (e.g. '## **Data** **availability**')
    cut_idx = len(lines)
    start_scan = int(len(lines) * 0.55)
    for i in range(start_scan, len(lines)):
        plain = re.sub(r"[*_`]+", "", lines[i]).strip()
        if plain and len(plain) < 120 and POST_TAIL_RE.match(plain):
            cut_idx = i
            break
    lines = lines[:cut_idx]

    # 2. Strip stray single-line watermarks & leading journal URL + author-asterisk line
    out: List[str] = []
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if POST_WATERMARK_RE.match(s):
            continue
        if idx < 4 and re.match(r"^www\.[a-z0-9.-]+\.(?:com|org|net)\s+", s, re.I):
            # Strip leading journal URL + title/author banner before first sentence after last '*'
            m = re.search(r"\*\s+([A-Z][a-z]+(?:\s+[a-z]+){2,})", s)
            if m:
                s = s[m.start(1) :]
            else:
                s = re.sub(r"^www\.[a-z0-9.-]+\.(?:com|org|net)\s+", "", s, flags=re.I)
        out.append(s)
    polished = "\n".join(out)
    polished = re.sub(r"\n{3,}", "\n\n", polished).strip()
    return CJK_RE.sub("", polished)


DOMAIN_LABEL = {
    "environment": "Environment (Biocementation / Bioremediation / Bioelectrochemical Systems)",
    "health": "Health (Microbial Therapeutics / Living Hydrogels / Probiotic Delivery)",
    "health_scilit": "Health (Microbial Therapeutics / Living Hydrogels / Probiotic Delivery)",
    "biomanufacturing": "Biomanufacturing (Living Biofactories / Immobilized Biocatalysts / Biomaterials)",
}


def n_tokens(text: str) -> int:
    return len(TOK.encode(text).ids)


def load_latest_synth() -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    with SYNTH_CACHE_PATH.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            did = r.get("doc_id")
            if not did:
                continue
            prev = latest.get(did)
            if prev is None or (not prev.get("ok") and r.get("ok")) or r.get("ok"):
                latest[did] = r
    return latest


def load_quarantined_ids() -> Set[str]:
    q: Set[str] = set()
    if not FLAGGED_PATH.is_file():
        return q
    with FLAGGED_PATH.open("r", encoding="utf-8") as fp:
        for line in fp:
            try:
                r = json.loads(line)
                sc = r.get("scores") or {}
                # Quarantine confirmed FAIL or severe factual/domain failure
                if (
                    str(sc.get("verdict", "")).upper() == "FAIL"
                    or sc.get("factual_grounding", 5) <= 2
                    or sc.get("domain_purity", 5) <= 2
                ):
                    q.add(r["doc_id"])
            except Exception:
                continue
    return q


def split_paragraphs_to_token_budget(text: str, max_toks: int) -> List[str]:
    """Split long scientific text cleanly on paragraph boundaries so each segment fits max_toks."""
    if n_tokens(text) <= max_toks:
        return [text]
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    segs: List[str] = []
    buf: List[str] = []
    buf_toks = 0
    for p in paras:
        pt = n_tokens(p)
        if pt > max_toks:
            if buf:
                segs.append("\n\n".join(buf))
                buf, buf_toks = [], 0
            # Sentence-level fallback split for giant paragraphs/tables
            words = p.split(" ")
            cur: List[str] = []
            for w in words:
                cur.append(w)
                if len(cur) >= 350 and n_tokens(" ".join(cur)) >= max_toks - 80:
                    segs.append(" ".join(cur))
                    cur = []
            if cur:
                segs.append(" ".join(cur))
            continue
        if buf_toks + pt + 2 > max_toks and buf:
            segs.append("\n\n".join(buf))
            buf = [p]
            buf_toks = pt
        else:
            buf.append(p)
            buf_toks += pt + 2
    if buf:
        segs.append("\n\n".join(buf))
    return segs


def format_qa_block(summary: str, qa_pairs: List[Dict[str, str]], header: str) -> str:
    parts: List[str] = []
    if summary:
        parts.append(f"### Scientific Synthesis\n{summary}")
    if qa_pairs:
        qlines = [f"### {header}"]
        for pair in qa_pairs:
            qlines.append(f"Question: {pair['q']}\nAnswer: {pair['a']}")
        parts.append("\n\n".join(qlines))
    return "\n\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_dois, sealed_dois = load_excluded_dois()
    all_excluded = val_dois | sealed_dois
    synth_map = load_latest_synth()
    quarantined = load_quarantined_ids()

    unpacked_docs: List[Dict[str, Any]] = []
    closed_book_pool: Dict[str, List[Dict[str, Any]]] = {
        "environment": [],
        "health": [],
        "biomanufacturing": [],
    }

    counters = {
        "total_cleaned_docs_seen": 0,
        "skipped_non_elm_by_qwen": 0,
        "skipped_quarantined_by_judge": 0,
        "included_papers_with_lmops_qa": 0,
        "included_papers_text_only_fallback": 0,
        "total_context_qa_embedded": 0,
        "total_closed_book_qa_embedded": 0,
    }

    with FULL_CLEANED_PATH.open("r", encoding="utf-8") as fp:
        for line in fp:
            rec = json.loads(line)
            counters["total_cleaned_docs_seen"] += 1
            did = rec["doc_id"]
            doi = rec["doi"]
            assert doi not in all_excluded, f"LEAKAGE DETECTED: {doi}"

            if did in quarantined:
                counters["skipped_quarantined_by_judge"] += 1
                continue

            srec = synth_map.get(did)
            raw_dom = rec["domain"]
            canon_dom = "health" if raw_dom in ("health", "health_scilit") else raw_dom
            dom_hdr = DOMAIN_LABEL.get(
                raw_dom, f"Engineering Living Materials — {canon_dom.title()}"
            )
            title = CJK_RE.sub("", rec.get("title") or "").strip()
            body = post_polish_body(rec["text"])

            if srec and srec.get("ok"):
                res = srec.get("result") or {}
                if not res.get("elm_relevant", True):
                    counters["skipped_non_elm_by_qwen"] += 1
                    continue
                counters["included_papers_with_lmops_qa"] += 1
                summary = CJK_RE.sub("", res.get("domain_summary") or "").strip()
                ctx_qa = res.get("context_qa") or []
                cb_qa = res.get("closed_book_qa") or []
                counters["total_context_qa_embedded"] += len(ctx_qa)
                counters["total_closed_book_qa_embedded"] += len(cb_qa)

                for item in cb_qa:
                    closed_book_pool[canon_dom].append(
                        {
                            "doc_id": did,
                            "doi": doi,
                            "task_type": item.get("task_type", "mechanism_causality"),
                            "q": CJK_RE.sub("", item["q"]).strip(),
                            "a": CJK_RE.sub("", item["a"]).strip(),
                        }
                    )

                qa_block = format_qa_block(
                    summary, ctx_qa, "Reading Comprehension & Mechanistic Analysis"
                )
                qa_toks = n_tokens(qa_block)
                # Split long papers into <= 3000-tok body sections; attach LMOps Reading Comprehension QA to the primary/final segment
                # For short/medium papers (<= 3400 tok body), keep complete text + QA in a single unified document!
                body_segs = split_paragraphs_to_token_budget(
                    body, max_toks=max(1200, 3600 - qa_toks)
                )
                for seg_i, seg in enumerate(body_segs):
                    hdr = f"Domain: {dom_hdr}\n"
                    if seg_i > 0 and title:
                        hdr = f"# {title} (Continued, Part {seg_i + 1}/{len(body_segs)})\n{hdr}"
                    # Attach Reading Comprehension QA to the LAST segment (and if 1 segment, it's complete paper + QA!)
                    if seg_i == len(body_segs) - 1 and qa_block:
                        full_text = f"{hdr}\n{seg}\n\n{qa_block}".strip()
                        track = "lmops_text_plus_qa"
                    else:
                        full_text = f"{hdr}\n{seg}".strip()
                        track = "cleaned_full_text_continuation"
                    unpacked_docs.append(
                        {
                            "doc_id": f"{did}::seg{seg_i + 1}",
                            "doi": doi,
                            "canonical_domain": canon_dom,
                            "source_domain": raw_dom,
                            "format": rec["format"],
                            "track": track,
                            "generator_model": srec.get("model", ""),
                            "tokens": n_tokens(full_text),
                            "text": full_text,
                        }
                    )
            else:
                # Fallback: keep cleaned full text only if it came from verified MinerU/Bio (not noisy unvetted health_scilit)
                if raw_dom == "health_scilit":
                    continue
                counters["included_papers_text_only_fallback"] += 1
                body_segs = split_paragraphs_to_token_budget(body, max_toks=3600)
                for seg_i, seg in enumerate(body_segs):
                    hdr = f"Domain: {dom_hdr}\n"
                    if seg_i > 0 and title:
                        hdr = f"# {title} (Continued, Part {seg_i + 1}/{len(body_segs)})\n{hdr}"
                    full_text = f"{hdr}\n{seg}".strip()
                    unpacked_docs.append(
                        {
                            "doc_id": f"{did}::txt_seg{seg_i + 1}",
                            "doi": doi,
                            "canonical_domain": canon_dom,
                            "source_domain": raw_dom,
                            "format": rec["format"],
                            "track": "cleaned_full_text_only",
                            "generator_model": "none",
                            "tokens": n_tokens(full_text),
                            "text": full_text,
                        }
                    )

    # Build Track B: Self-Contained Closed-Book Mechanism Q&A Packs (grouped 5 per pack by domain)
    rng = random.Random(20261216)
    cb_packs_count = 0
    for dom, items in sorted(closed_book_pool.items()):
        rng.shuffle(items)
        pack_size = 5
        for idx in range(0, len(items), pack_size):
            grp = items[idx : idx + pack_size]
            if not grp:
                continue
            cb_packs_count += 1
            header = f"# Engineering Living Materials — Mechanistic & Process Reasoning Q&A\nDomain: {DOMAIN_LABEL[dom]}"
            body_qa = "\n\n".join(f"Question: {x['q']}\nAnswer: {x['a']}" for x in grp)
            text = f"{header}\n\n{body_qa}".strip()
            unpacked_docs.append(
                {
                    "doc_id": f"closed_book_pack::{dom}::{cb_packs_count:04d}",
                    "doi": ",".join(sorted({x["doi"] for x in grp})),
                    "canonical_domain": dom,
                    "source_domain": dom,
                    "format": "lmops_closed_book_qa",
                    "track": "lmops_closed_book_qa_pack",
                    "generator_model": "hybrid",
                    "tokens": n_tokens(text),
                    "text": text,
                }
            )

    # Hard quality & schema assertions across ALL unpacked docs
    for d in unpacked_docs:
        assert d["text"].strip(), f"Empty text in {d['doc_id']}"
        assert not CJK_RE.search(d["text"]), f"CJK violation in {d['doc_id']}"
        for single_doi in d["doi"].split(","):
            assert single_doi not in all_excluded, (
                f"LEAKAGE in unpacked doc: {single_doi}"
            )

    # Write unpacked standard CPT JSONL (`{"text": ...}`) + aligned `.meta.jsonl`
    unpacked_path = OUT_DIR / "elm_cpt_docs_unpacked.jsonl"
    unpacked_meta_path = OUT_DIR / "elm_cpt_docs_unpacked.meta.jsonl"
    with (
        unpacked_path.open("w", encoding="utf-8") as f_txt,
        unpacked_meta_path.open("w", encoding="utf-8") as f_meta,
    ):
        for d in unpacked_docs:
            f_txt.write(json.dumps({"text": d["text"]}, ensure_ascii=False) + "\n")
            meta = {k: v for k, v in d.items() if k != "text"}
            f_meta.write(json.dumps(meta, ensure_ascii=False) + "\n")


main()
