import sys, pathlib, collections, json, hashlib

o = pathlib.Path(sys.argv[1])
from tokenizer_v2 import TokenCounter

tc = TokenCounter()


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


counts = collections.Counter()
seen = set()
dois = set()
with (
    open(o / "source/docs.jsonl") as f,
    open(o / "chunks.jsonl", "w") as g,
    open(o / "fresh.jsonl", "w") as h,
    open(o / "audit.jsonl", "w") as audit,
):
    for j, line in enumerate(f, 1):
        a = json.loads(line)
        root = o / "jobs" / str(j)
        info = json.load(open(root / "done.json"))
        assert info["doi"] == a[0]["doi"] and info["doi"] not in dois
        dois.add(info["doi"])
        for x in a:
            cid = x["chunk_id"]
            res = dict(context_qa=[], closed_book_qa=[], chunk_summary="")
            for k, p in info["selected"].items():
                if p["cid"] != cid:
                    continue
                i = p["chosen"]
                v = json.load(open(root / (k + ".json")))["result"]
                fact = i in (13, 14, 15)
                q, b, e = [
                    " ".join(str(v.get(z, "")).split())
                    for z in (
                        ["claim", "rationale", "evidence"]
                        if fact
                        else ["q", "a", "quote"]
                    )
                ]
                status = "candidate"
                if v.get("skip"):
                    status = "skip"
                elif not q or not b:
                    status = "missing"
                elif fact and (
                    "?" in q
                    or v.get("verdict")
                    not in ["Supported", "Refuted", "Insufficient Evidence"]
                ):
                    status = "format"
                elif len(e.split()) < 5 or clean(e) not in clean(x["text"]):
                    status = "quote"
                elif q.casefold() in seen:
                    status = "duplicate"
                elif tc.count(q + " " + b) > 400:
                    status = "length"
                counts[status] += 1
                print(
                    json.dumps(
                        dict(j=j, k=k, card=i, status=status, doi=x["doi"], cid=cid)
                    ),
                    file=audit,
                )
                if status != "candidate":
                    continue
                seen.add(q.casefold())
                if fact:
                    b = v["verdict"] + ". " + b
                scope = "closed_book_qa" if 28 <= i <= 30 else "context_qa"
                res[scope].append(
                    dict(
                        slot_id=str(j) + "-" + k,
                        card_id=i,
                        q=q,
                        a=b,
                        evidence=e,
                        task_type="card_" + str(i),
                        qa_scope=scope,
                    )
                )
                x["qa_quota"] += 1
                x["task_cards"].append(dict(id=i))
                x["chunk_role"] = "qa"
            print(json.dumps(x, ensure_ascii=False), file=g)
            print(
                json.dumps(
                    dict(
                        chunk_id=cid,
                        doi=x["doi"],
                        doc_id=x["doc_id"],
                        body_sha256=hashlib.sha256(x["text"].encode()).hexdigest(),
                        ok=True,
                        result=res,
                    )
                ),
                file=h,
            )
print(len(dois), counts)
assert len(dois) > 0 and counts["candidate"] > 0
