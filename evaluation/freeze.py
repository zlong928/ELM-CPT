import json, re, random, collections
from pathlib import Path
import sys

o = Path(sys.argv[1])
docs = list(map(json.loads, open(o / "sources.jsonl")))
random.Random(33).shuffle(docs)


def norm(s):
    return " ".join(str(s).lower().strip().rstrip(".").split())


groups = collections.defaultdict(list)
seen = set()
titles = {x["doi"]: x["title"] for x in docs}


def scope(d):
    t = " ".join([titles[d["doi"]]] + d["sentences"])
    return (
        "linked"
        if re.search(
            r"myceli|biofilm|biocement|bio.cement|MICP|microbial fuel|\bMFCs?\b|bacterial cellulose|biocomposite|biomineral|living material|encapsulat|immobili[sz]|bioelectro|bioanode|biocathode|bio.concrete|biosensor|bioprint|bioink|microalga|bioreactor|bacterial nanocellulose|biofabricat|bio.hybrid",
            t,
            re.I,
        )
        else "adjacent"
    )


for i, d in enumerate(docs):
    f = o / f"1_{i}.json"
    if not f.exists():
        continue
    a, b = [json.loads((o / f"{k}_{i}.json").read_text()) for k in [0, 1]]
    assert a["worker"] != b["worker"]
    ss = d["sentences"]
    for x, y in zip(a["items"], b["items"]):
        q = str(x.get("q", "")).strip()
        ans = norm(x.get("a", ""))
        kind = x.get("type")
        if (
            not 30 <= len(q) <= 320
            or norm(q) in seen
            or ans in ("", "skip", "none")
            or ans != norm(y.get("a", ""))
        ):
            continue
        if re.search(
            r"injection|dosage|mice|tumor|cancer|gene expression|knockout|mutant|plasmid|promoter|OD600|growth medium|incubat|temperature for|concentration of|procedure|protocol|cultiv|inocul|pathogen|viral|gene |strain engineering|antibiotic|infection|therap|vaccine|plasmid|synthesi|optimi|dosage|how (?:to|can|should)|which sentence|excerpt \d|sentence \d",
            q,
            re.I,
        ):
            continue
        try:
            e = sorted(set(map(int, x["e"])))
            if e != sorted(set(map(int, y["e"]))) or any(
                j < 1 or j > len(ss) for j in e
            ):
                continue
        except Exception:
            continue
        if kind == "claim":
            if ans not in ["supported", "refuted", "unknown"] or bool(e) == (
                ans == "unknown"
            ):
                continue
            group = ans
        elif kind in ["short", "compare"]:
            if (
                not e
                or len(ans) > 75
                or (kind == "short" and norm(ans) in norm(q))
                or not any(ans in norm(ss[j - 1]) for j in e)
            ):
                continue
            group = kind
        else:
            continue
        seen.add(norm(q))
        groups[group].append(
            dict(
                index=i,
                doi=d["doi"],
                scope=scope(d),
                domain=d["domain"],
                kind=kind,
                question=q,
                answer=ans,
                evidence=e,
            )
        )
print({k: len(v) for k, v in groups.items()})
if __name__ == "__main__" and "release" in __import__("sys").argv:
    rng = random.Random(247)
    n = min(len(groups[x]) for x in ["supported", "refuted", "unknown"])
    rows = []
    for k, v in groups.items():
        rng.shuffle(v)
        rows.extend(v[:n] if k not in ("short", "compare") else v)
    rng.shuffle(rows)
    assert rows
    print(
        len(rows),
        len(set(x["doi"] for x in rows)),
        collections.Counter(x["domain"] for x in rows),
    )
    with open(o / "blind.jsonl", "x") as blind, open(o / "gold.jsonl", "x") as gold:
        for j, x in enumerate(rows):
            uid = f"ELM{j:04}"
            ctx = "\n".join(
                f"[{k}] {z}" for k, z in enumerate(docs[x["index"]]["sentences"], 1)
            )
            desc = (
                "Judge as supported, refuted or unknown (insufficient evidence). Claim"
                if x["kind"] == "claim"
                else "Copy the shortest exact answer phrase from the excerpts. Question"
            )
            prompt = (
                "Use only the numbered excerpts. Append | and minimal evidence numbers separated by commas, or 0 for unknown.\n"
                + ctx
                + "\n"
                + desc
                + ": "
                + x["question"]
                + "\nAnswer:"
            )
            print(json.dumps(dict(id=uid, prompt=prompt)), file=blind)
            print(json.dumps(dict(id=uid, **x)), file=gold)
