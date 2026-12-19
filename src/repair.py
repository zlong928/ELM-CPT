import re, json, collections, hashlib, sys
from pathlib import Path


def rows(p):
    return map(json.loads, open(p))


src = Path(sys.argv[1])
out = src / "filtered"
out.mkdir(exist_ok=True)


def dump(f, x):
    print(json.dumps(x, ensure_ascii=False), file=f)


def clean(s):
    return " ".join(
        s.replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
        .replace("\u00ad", "")
        .split()
    )


bad = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\ufffd\ue000-\uf8ff\x00-\x08\x0b\x0c\x0e-\x1f]|Ã.|â€|Â[°±µ ]|[А-Яа-я]{3,}|[\u0600-\u06ff]{3,}|\(cid:\d+\)"
)
lang = {l.split("\t")[0]: l.split("\t")[1].strip() for l in open(src / "language.tsv")}
title = (
    {r["doi"]: (r["title"], r.get("source", "")) for r in rows(src / "titles.jsonl")}
    if (src / "titles.jsonl").exists()
    else {}
)
v = {l.strip() for l in open(sys.argv[2])}


def windows(t):
    w = re.findall("[a-z0-9]+", t.lower())
    for j in range(len(w) - 49):
        yield " ".join(w[j : j + 50])


held = {z for r in rows(sys.argv[3]) for z in windows(r["text"])}
overlap = {
    x["chunk_id"]
    for x in rows(src / "chunks.jsonl")
    if any(z in held for z in windows(x["text"]))
}
c = collections.Counter()
seen = set()
keep = set()
count = collections.Counter()
with (
    open(out / "chunks.jsonl", "w") as g,
    open(out / "fresh.jsonl", "w") as h,
    open(out / "excluded_chunks.jsonl", "w") as audit,
):
    for x, r in zip(rows(src / "chunks.jsonl"), rows(src / "fresh.jsonl"), strict=True):
        d = x["doi"]
        cid = x["chunk_id"]
        t = x["text"]
        assert (
            d not in v
            and r["doi"] == d
            and cid == r["chunk_id"]
            and hashlib.sha256(t.encode()).hexdigest() == r["body_sha256"]
        )
        x["title"] = title.get(d, (x["title"], ""))[0]
        if bad.search(x["title"]):
            x["title"] = ""
        why = ""
        if cid in overlap:
            why = "same_50_words_as_val"
        elif bad.search(t + " " + x["section_title"]):
            why = "encoding_or_script"
        elif lang[cid] != "en":
            why = "language_" + lang[cid]
        elif "Question: " in t or "<|endoftext|>" in t:
            why = "reserved_marker"
        qa = r["result"]["context_qa"] + r["result"]["closed_book_qa"]
        if any(
            bad.search(q["q"] + q["a"])
            or "Question: " in q["q"] + q["a"]
            or clean(q["evidence"]) not in clean(t)
            for q in qa
        ):
            why = "qa_check"
        key = hashlib.sha256(" ".join(t.split()).encode()).digest()
        if not why and key in seen:
            why = "duplicate_body"
        if why:
            dump(
                audit,
                dict(doi=d, chunk_id=cid, reason=why, slots=[q["slot_id"] for q in qa]),
            )
            c[why] += 1
            c["qa_out"] += len(qa)
            continue
        seen.add(key)
        keep.add(d)
        c["qa_in"] += len(qa)
        count.update(q["card_id"] for q in qa)
        dump(g, x)
        dump(h, r)
print(len(keep), len(seen), len(count), c, flush=True)
