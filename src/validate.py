"""Independent structural audit. No scientific correctness inferred."""

import sys, json, hashlib
from pathlib import Path
from collections import Counter
from tokenizer_v2 import TokenCounter, SHA, mcq, LIMIT


def rows(f):
    return list(map(json.loads, Path(f).read_text().splitlines()))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(o, source):
    tc = TokenCounter()
    path = o / "train_packed_4096_v2.jsonl"
    manifest = json.loads((o / "dataset_manifest_v2.json").read_text())
    require(
        manifest["tokenizer_sha256"] == SHA and manifest["mode"] == "real_synthesized",
        "wrong provenance",
    )
    chunks = rows(source)
    byid = {x["chunk_id"]: x for x in chunks}
    require(len(byid) == len(chunks) > 0, "duplicate or missing chunks")
    norm = lambda x: x.strip().lower().replace("/", "-")
    blocked = set()
    for dom in ("environment", "health", "biomanufacturing"):
        f = (
            Path.home()
            / "models/modelscope_workspace/elm_simbench_v2/reports"
            / f"{dom}_qwen_curated_alpaca_v1/split_manifest.json"
        )
        split = json.loads(f.read_text())["doi_by_split"]
        for key in ("val", "sealed_test"):
            blocked.update(map(norm, split[key]))
    require(not blocked.intersection(norm(x["doi"]) for x in chunks), "heldout DOI")
    units = {}
    lengths = []
    seen = set()
    for i, (row, line) in enumerate(
        zip(rows(path), rows(o / "lineage.jsonl"), strict=True), 1
    ):
        require(list(row) == ["text"] and row["text"].strip(), "bad schema")
        t = row["text"]
        n = tc.count(t)
        require(
            t not in seen and n <= LIMIT and n == line["tokens"], f"bad packed row {i}"
        )
        seen.add(t)
        lengths.append(n)
        for uid, part in zip(
            line["unit_ids"], t.split("\n<|endoftext|>\n"), strict=True
        ):
            require(uid not in units, "duplicate unit")
            units[uid] = part
            if not uid.startswith("closed_book_pack::"):
                key = uid.removesuffix("::rev_upsample")
                require(
                    byid[key]["text"] in part.split("Question: ", 1)[0],
                    "body missing " + key,
                )
    require(set(byid) <= units.keys(), "lost source chunk")
    qa = rows(o / "qa_accepted.jsonl")
    keys = set()
    mc = 0
    expected = Counter()
    for q in qa:
        uid = q["chunk_id"]
        require(byid[uid]["doi"] == q["doi"], "source mismatch")
        key = " ".join(q["q"].casefold().split())
        require(key and key not in keys and q["a"].strip(), "empty/duplicate QA")
        keys.add(key)
        if q["task_type"] == "hard_mcq_cot":
            require(mcq(q["q"], q["a"]) == q["mcq"], "mcq mismatch")
            mc += 1
        pair = q["q"] + "\nAnswer: " + q["a"]
        if q["qa_scope"] == "context_qa":
            require("Question: " + pair in units[uid], "missing context QA")
        else:
            require(q["qa_scope"] == "closed_book_qa", "unknown scope")
        expected[pair] += 1
    actual = Counter(
        z.strip()
        for k, u in units.items()
        if not k.endswith("::rev_upsample")
        for z in u.split("Question: ")[1:]
    )
    require(actual == expected, "unexpected or missing QA")
    require(
        sum(lengths) == manifest["total_tokens"]
        and len(lengths) == manifest["packed_4096_sequences"]
        and max(lengths) == manifest["max_tokens_per_4096_seq"],
        "statistics mismatch",
    )
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"],
        "sha256 mismatch",
    )
    return dict(
        status="STRUCTURAL_PASS",
        papers=len({x["doi"] for x in chunks}),
        chunks=len(chunks),
        qa=len(qa),
        mcq=mc,
        sequences=len(lengths),
        max_tokens=max(lengths),
        total_tokens=sum(lengths),
        tokenizer_sha256=SHA,
        semantic_review="pending",
    )


if __name__ == "__main__":
    o = Path(sys.argv[1])
    report = o / "validation_report.json"
    try:
        result = validate(o, sys.argv[2])
    except Exception as err:
        report.write_text(json.dumps(dict(status="FAILED", error=str(err))))
        raise
    report.write_text(json.dumps(result, indent=2))
    print(result)
