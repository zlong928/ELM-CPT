import json, random, collections, tokenizers
from pathlib import Path
import sys

p = Path(sys.argv[1])
o = Path(sys.argv[2])
o.mkdir(exist_ok=True)


def rows(f):
    return map(json.loads, open(f))


def dump(f, r):
    print(json.dumps(r, ensure_ascii=False), file=f)


drop = "10.1002-ange.202002649"
syn = {r["doi"]: r["result"] for r in rows(p / "raw_lmops_cache.jsonl") if r["ok"]}
drops = [
    drop,
    "10.1046-j.1365-313x.1999.00571.x",
    "10.12182-20240360207",
    "10.1002-advs.202504802",
]
a = []
domains = collections.defaultdict(list)
for r, m in zip(
    rows(p / "elm_cpt_docs_unpacked.jsonl"),
    rows(p / "elm_cpt_docs_unpacked.meta.jsonl"),
    strict=True,
):
    d = m["doi"]
    t = r["text"]
    if d in drops:
        continue
    for drop in drops:
        if drop not in d.split(","):
            continue
        qa = syn[drop]["closed_book_qa"]
        for q in qa:
            s = "\n\nQuestion: " + q["q"] + "\nAnswer: " + q["a"]
            assert s in t
            t = t.replace(s, "")
        m["doi"] = ",".join(x for x in d.split(",") if x != drop)
    if m["track"] == "lmops_text_plus_qa":
        domains[m["source_domain"]].append(d)
    a.append((t, m))
tok = tokenizers.Tokenizer.from_file(sys.argv[3])


def lengths(a):
    return [
        len(e.ids)
        for i in range(0, len(a), 256)
        for e in tok.encode_batch(a[i : i + 256], add_special_tokens=False)
    ]


random.Random(20261216).shuffle(a)
n = lengths([t for t, m in a])
print(max(n), min(n), flush=True)
b = []
g = []
z = 0
for (t, m), l in zip(a, n):
    if z + l + 3 > 4096 and g:
        b.append(g)
        g = []
        z = 0
    g.append((t, m))
    z += l + 3
if g:
    b.append(g)
texts = ["\n<|endoftext|>\n".join(t for t, m in g) for g in b]
ns = lengths(texts)
print(len(ns), max(ns), sum(ns), len(set(texts)), flush=True)
assert max(ns) <= 4096 and len(set(texts)) == len(ns)
with open(o / "train_packed_4096.jsonl", "w") as f, open(o / "lineage.jsonl", "w") as h:
    for t, g, l in zip(texts, b, ns):
        dump(f, dict(text=t))
        dump(
            h,
            dict(tokens=l, parts=[dict(doi=m["doi"], track=m["track"]) for _, m in g]),
        )
