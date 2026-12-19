"""Pack verified chunks using domain-wise greedy TF-IDF ordering."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from tokenizer_v2 import TokenCounter, LIMIT, mcq, SHA

EOS_SEP = "\n<|endoftext|>\n"
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

DOMAIN_LABEL = {
    "environment": "Environment (Biocementation / Bioremediation / Bioelectrochemical Systems)",
    "health": "Health (Living Therapeutics / Engineered Probiotics / Hydrogel Delivery)",
    "biomanufacturing": "Biomanufacturing (Bacterial Cellulose / Mycelium Composites / Living Biofactories)",
    "cross_domain": "Cross-Domain ELM (Synthetic Biofilms / Gene Circuits / Biocontainment / Biosensors)",
}


def tfidf_nearest_neighbor_order(units: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order units within each domain along a greedy cosine-similarity chain so neighbors share topics."""
    if len(units) <= 2:
        return units

    by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for u in units:
        by_dom[u["domain"]].append(u)

    ordered_all: List[Dict[str, Any]] = []
    for dom in sorted(by_dom):
        grp = by_dom[dom]
        if len(grp) <= 2:
            ordered_all.extend(grp)
            continue

        # Lightweight TF-IDF vectors on title + section_title + first 600 chars
        docs_tokens = []
        df = Counter()
        for u in grp:
            toks = re.findall(
                r"[a-z][a-z0-9\-]{3,}",
                (
                    u.get("title", "")
                    + " "
                    + u.get("section_title", "")
                    + " "
                    + u["text"][:600]
                ).lower(),
            )
            tf = Counter(toks)
            docs_tokens.append(tf)
            for w in tf:
                df[w] += 1
        n = len(grp)
        vecs = []
        for tf in docs_tokens:
            v = {w: c * math.log((n + 1) / (df[w] + 1)) for w, c in tf.items()}
            norm = math.sqrt(sum(val * val for val in v.values())) or 1.0
            vecs.append({w: val / norm for w, val in v.items()})

        import ctypes as ct

        lib = ct.CDLL(str(Path(__file__).with_name("chain.so").resolve()))
        vocab = {}
        ids = {}
        offset = [0]
        words = []
        vals = []
        for v in vecs:
            for w, f in v.items():
                words.append(vocab.setdefault(w, len(vocab)))
                vals.append(f)
            offset.append(len(words))
        ints = lambda a: (ct.c_int * len(a))(*a)
        out = (ct.c_int * n)()
        lib.order.restype = None
        lib.order(
            n,
            len(vocab),
            ints(offset),
            ints(words),
            (ct.c_double * len(vals))(*vals),
            ints([ids.setdefault(g["doc_id"], len(ids)) for g in grp]),
            out,
        )
        assert sorted(out) == list(range(n))
        ordered_all.extend(grp[i] for i in out)
    return ordered_all


def format_lmops_unit(
    ch: Dict[str, Any],
    summary: str,
    ctx_qa: List[Dict[str, Any]],
    tc: TokenCounter,
) -> Dict[str, Any]:
    dom_hdr = DOMAIN_LABEL.get(
        ch["domain"], f"Engineering Living Materials — {ch['domain']}"
    )
    kind = "Review" if ch["is_review"] else "Research Article"
    hdr = f"# {ch['title']} [{kind} — {ch['section_title']}]\nDomain: {dom_hdr}\n"
    if not ch["title"].strip():
        hdr = f"# {kind} — {ch['section_title']}\nDomain: {dom_hdr}\n"
    raw_body = f"{hdr}\n{ch['text']}".strip()

    synth_parts: List[str] = []
    if summary:
        synth_parts.append(f"### Scientific Synthesis\n{summary}")
    qa_only_parts: List[str] = []
    if ctx_qa:
        qlines = ["### Context-Grounded Scientific Q&A"]
        for pair in ctx_qa:
            qa_str = f"Question: {pair['q']}\nAnswer: {pair['a']}"
            qlines.append(qa_str)
            qa_only_parts.append(qa_str)
        synth_parts.append("\n\n".join(qlines))

    synth_block = "\n\n".join(synth_parts).strip()
    full_text = f"{raw_body}\n\n{synth_block}".strip() if synth_block else raw_body
    return {
        "unit_id": ch["chunk_id"],
        "doc_id": ch["doc_id"],
        "doi": ch["doi"],
        "domain": ch["domain"],
        "title": ch["title"],
        "section_title": ch["section_title"],
        "is_review": ch["is_review"],
        "elm_tier": ch["elm_tier"],
        "review_weight": ch.get("review_weight", 1.0),
        "track": "lmops_text_plus_qa" if ctx_qa else "prose_buffer_only",
        "n_qa": len(ctx_qa),
        "task_types": [x["task_type"] for x in ctx_qa],
        "tokens": tc.count(full_text),
        "qa_tokens": tc.count("\n\n".join(qa_only_parts)) if qa_only_parts else 0,
        "synth_tokens": tc.count(synth_block) if synth_block else 0,
        "text": full_text,
    }


def make_simulated_qa(card: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic ~115-token placeholder QA strictly for dry-run packing budget simulation."""
    q = (
        f"[SIMULATED {card['task_type']}] Analyze the quantitative relationship between chassis activity, "
        f"matrix transport resistance, and performance metrics reported for this engineered living material system?"
    )
    a = (
        f"[SIMULATED {card['qa_scope']}] Increasing matrix crosslinking density elevates mechanical modulus and "
        f"structural retention while reducing effective pore diffusivity, which lowers substrate flux to embedded cells "
        f"beyond the critical thickness threshold and produces a predictable trade-off in long-term viability and yield."
    )
    return {
        "slot_id": card["slot_id"],
        "qa_scope": card["qa_scope"],
        "task_type": card["task_type"],
        "q": q,
        "a": a,
    }


def pack_units_4096(
    units: List[Dict[str, Any]],
    tc: TokenCounter,
    max_len: int = LIMIT,
    lookahead: int = 20,
) -> List[Dict[str, Any]]:
    """Topic-preserving local Best-Fit packing: stays within a sliding neighborhood of the
    TF-IDF topic chain while pairing units that best fill <=max_len (eliminating ~2k-tok half-empty seqs)."""
    sep_toks = tc.count(EOS_SEP)
    remaining = list(units)
    packed: List[Dict[str, Any]] = []

    while remaining:
        first = remaining.pop(0)
        if first["tokens"] > min(max_len, LIMIT):
            raise ValueError("Oversize unit: " + first["unit_id"])
        cur_units = [first]
        cur_toks = first["tokens"]

        while remaining:
            budget = max_len - cur_toks - sep_toks
            if budget < 200:
                break
            window = min(len(remaining), lookahead)
            best_idx = -1
            best_toks = -1
            for i in range(window):
                ut = remaining[i]["tokens"]
                if ut <= budget and ut > best_toks:
                    best_toks = ut
                    best_idx = i
            if best_idx == -1:
                break
            if (
                tc.count(
                    EOS_SEP.join(
                        [u["text"] for u in cur_units] + [remaining[best_idx]["text"]]
                    )
                )
                > max_len
            ):
                break
            nxt = remaining.pop(best_idx)
            cur_units.append(nxt)
            cur_toks += sep_toks + nxt["tokens"]

        blob = EOS_SEP.join(u["text"] for u in cur_units)
        tot_tok = tc.count(blob)
        if tot_tok > min(max_len, LIMIT):
            raise ValueError("Packed overflow")
        tot_qa = sum(u["n_qa"] for u in cur_units)
        tot_qa_tok = sum(u["qa_tokens"] for u in cur_units)
        tot_synth_tok = sum(u["synth_tokens"] for u in cur_units)
        rev_tok = sum(u["tokens"] for u in cur_units if u["is_review"])
        packed.append(
            {
                "text": blob,
                "tokens": tot_tok,
                "n_units": len(cur_units),
                "n_qa": tot_qa,
                "qa_tokens": tot_qa_tok,
                "synth_tokens": tot_synth_tok,
                "review_tokens": rev_tok,
                "unit_ids": [u["unit_id"] for u in cur_units],
                "tracks": [u["track"] for u in cur_units],
            }
        )
    return packed


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for b in iter(lambda: fp.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--synth-cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--max-len",
        type=int,
        default=LIMIT,
        choices=range(1, LIMIT + 1),
        metavar="1..4080",
    )
    ap.add_argument(
        "--simulate-qa",
        action="store_true",
        help="Use deterministic ~115-tok simulated QAs when synth cache is absent",
    )
    ap.add_argument("--apply-review-weight", action="store_true", default=False)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tc = TokenCounter()
    import functools

    tc.count = functools.lru_cache(128)(tc.count)

    # Load synth cache if available
    synth_map: Dict[str, Dict[str, Any]] = {}
    cache_p = Path(args.synth_cache)
    if cache_p.is_file():
        with cache_p.open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("ok") and r.get("chunk_id"):
                    synth_map[r["chunk_id"]] = r

    chunks = [json.loads(l) for l in open(args.chunks, encoding="utf-8") if l.strip()]

    units: List[Dict[str, Any]] = []
    closed_book_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    used_simulated = 0

    accepted, rejected = [], []
    for ch in chunks:
        cid = ch["chunk_id"]
        if ch["qa_quota"] == 0:
            summary, ctx_qa, cb_qa = "", [], []
        elif cid in synth_map:
            rec = synth_map[cid]
            if (
                rec.get("body_sha256")
                != hashlib.sha256(ch["text"].encode()).hexdigest()
                or rec["doi"] != ch["doi"]
            ):
                raise ValueError("Stale or unbound QA cache: " + cid)
            res = rec["result"]
            summary = res.get("chunk_summary", "")
            ctx_qa = res.get("context_qa", [])
            cb_qa = res.get("closed_book_qa", [])
        elif args.simulate_qa:
            used_simulated += 1
            summary = f"[SIMULATED SUMMARY] Core ELM mechanism and quantitative trade-offs in {ch['section_title']}."
            ctx_qa = [
                make_simulated_qa(c)
                for c in ch["task_cards"]
                if c["qa_scope"] == "context_qa"
            ]
            cb_qa = [
                make_simulated_qa(c)
                for c in ch["task_cards"]
                if c["qa_scope"] == "closed_book_qa"
            ]
        else:
            summary, ctx_qa, cb_qa = "", [], []
            rejected.append(dict(chunk_id=cid, reason="no_valid_synthesis"))

        def audit(items):
            kept = []
            for item in items:
                q = dict(item, chunk_id=cid, doi=ch["doi"])
                try:
                    if q["task_type"] == "hard_mcq_cot":
                        q["mcq"] = mcq(q["q"], q["a"])
                    if not q["q"].strip() or not q["a"].strip():
                        raise ValueError("empty")
                except ValueError as err:
                    rejected.append(dict(q, reason=str(err)))
                    continue
                q["est_tokens"] = tc.count(q["q"] + "\n" + q["a"])
                kept.append(q)
                accepted.append(q)
            return kept

        ctx_qa, cb_qa = audit(ctx_qa), audit(cb_qa)

        unit = format_lmops_unit(ch, summary, ctx_qa, tc)
        units.append(unit)

        # Apply review upsampling weight (2.0x for tier1/v1 material reviews; 1.5x for tier2 reviews)
        if args.apply_review_weight and ch["is_review"]:
            w = float(ch.get("review_weight", 1.5))
            if w >= 2.0 or (w >= 1.5 and (ch["chunk_index"] % 2 == 1)):
                # Reverse QA order on upsampled copy to vary token trajectories
                u2 = format_lmops_unit(ch, summary, list(reversed(ctx_qa)), tc)
                u2["unit_id"] = f"{cid}::rev_upsample"
                units.append(u2)

        for item in cb_qa:
            closed_book_by_dom[ch["domain"]].append(
                {
                    **item,
                    "doc_id": ch["doc_id"],
                    "doi": ch["doi"],
                    "is_review": ch["is_review"],
                }
            )

    # Pack Closed-Book QA into compact self-contained packs (4-5 QAs per pack)
    rng = random.Random(20261217)
    cb_packs = 0
    for dom, items in sorted(closed_book_by_dom.items()):
        rng.shuffle(items)
        for i in range(0, len(items), 4):
            grp = items[i : i + 4]
            if not grp:
                continue
            cb_packs += 1
            hdr = f"# Engineering Living Materials — Self-Contained Mechanistic & Design Q&A\nDomain: {DOMAIN_LABEL.get(dom, dom)}"
            qa_str = "\n\n".join(f"Question: {x['q']}\nAnswer: {x['a']}" for x in grp)
            full_text = f"{hdr}\n\n{qa_str}".strip()
            tot_t = tc.count(full_text)
            qa_t = tc.count(qa_str)
            units.append(
                {
                    "unit_id": f"closed_book_pack::{dom}::{cb_packs:04d}",
                    "doc_id": ",".join(sorted({x["doc_id"] for x in grp})),
                    "doi": ",".join(sorted({x["doi"] for x in grp})),
                    "domain": dom,
                    "title": "Closed-Book ELM Mechanistic Reasoning",
                    "section_title": "Closed-Book Pack",
                    "is_review": any(x["is_review"] for x in grp),
                    "elm_tier": "closed_book_pack",
                    "review_weight": 1.0,
                    "track": "lmops_closed_book_qa_pack",
                    "n_qa": len(grp),
                    "task_types": [x["task_type"] for x in grp],
                    "tokens": tot_t,
                    "qa_tokens": qa_t,
                    "synth_tokens": tot_t,
                    "text": full_text,
                }
            )

    # Pack prose_buffer units separately from QA-bearing units so 15%-20% of 4096 sequences remain pure prose
    qa_units = [u for u in units if u["n_qa"] > 0]
    prose_units = [u for u in units if u["n_qa"] == 0]
    ordered_qa = tfidf_nearest_neighbor_order(qa_units)
    ordered_prose = tfidf_nearest_neighbor_order(prose_units)
    packed_4096 = pack_units_4096(
        ordered_qa, tc, max_len=args.max_len
    ) + pack_units_4096(ordered_prose, tc, max_len=args.max_len)
    rng.shuffle(packed_4096)
    ordered_units = ordered_qa + ordered_prose

    p_path = out_dir / "train_packed_4096_v2.jsonl"
    with p_path.open("w", encoding="utf-8") as fp:
        for seq in packed_4096:
            assert not CJK_RE.search(seq["text"]), "CJK found in packed_4096!"
            fp.write(json.dumps({"text": seq["text"]}, ensure_ascii=False) + "\n")

    for name, rows in [
        ("qa_accepted", accepted),
        ("qa_quarantine", rejected),
        (
            "lineage",
            [dict(unit_ids=x["unit_ids"], tokens=x["tokens"]) for x in packed_4096],
        ),
    ]:
        with (out_dir / (name + ".jsonl")).open("w") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
    # Compute the 3 decoupled CPT metrics
    n_seq = len(packed_4096)
    qa_seqs = sum(1 for s in packed_4096 if s["n_qa"] > 0)
    tot_toks = sum(s["tokens"] for s in packed_4096)
    tot_qa = sum(s["n_qa"] for s in packed_4096)
    tot_qa_toks = sum(s["qa_tokens"] for s in packed_4096)
    tot_synth_toks = sum(s["synth_tokens"] for s in packed_4096)
    tot_rev_toks = sum(s["review_tokens"] for s in packed_4096)

    manifest = {
        "tokenizer_sha256": SHA,
        "status": "UNVERIFIED",
        "mode": "simulated_dry_run" if used_simulated > 0 else "real_synthesized",
        "tokenizer_mode": tc.mode,
        "units_total": len(ordered_units),
        "closed_book_packs": cb_packs,
        "packed_4096_sequences": n_seq,
        "total_tokens": tot_toks,
        "decoupled_metrics": {
            "1_qa_bearing_seq_pct": round(100.0 * qa_seqs / max(1, n_seq), 2),
            "1_zero_qa_seq_pct": round(100.0 * (n_seq - qa_seqs) / max(1, n_seq), 2),
            "2_avg_qa_per_4096_seq": round(tot_qa / max(1, n_seq), 2),
            "2_avg_tokens_per_qa": round(tot_qa_toks / max(1, tot_qa), 1),
            "3_qa_only_token_share_pct": round(
                100.0 * tot_qa_toks / max(1, tot_toks), 2
            ),
            "3_synthetic_block_token_share_pct": round(
                100.0 * tot_synth_toks / max(1, tot_toks), 2
            ),
        },
        "review_token_share_pct": round(100.0 * tot_rev_toks / max(1, tot_toks), 2),
        "avg_tokens_per_4096_seq": round(tot_toks / max(1, n_seq), 1),
        "max_tokens_per_4096_seq": max((s["tokens"] for s in packed_4096), default=0),
        "sha256": sha256_file(p_path),
    }
    (out_dir / "dataset_manifest_v2.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
