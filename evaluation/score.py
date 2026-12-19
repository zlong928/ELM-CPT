"""Compare models on the frozen benchmark. Report counts and paired DOI bootstrap intervals."""

import json, sys, re, collections, random, unicodedata
from pathlib import Path


def read(file):
    rows = list(map(json.loads, open(file)))
    d = {r["id"]: r for r in rows}
    if len(d) != len(rows):
        raise ValueError("duplicate ID")
    return d


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).lower().strip().rstrip(".").split())


def compute(row, s):
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    if "<think>" in s:
        s = ""
    line = (s.strip().splitlines() or [""])[0]
    a, _, e = line.partition("|")
    a = norm(re.sub(r"^answer\s*:\s*", "", a, flags=re.I))
    e = re.sub(r"[\[\]\s]", "", e)
    valid = bool(re.fullmatch(r"\d+(,\d+)*", e))
    key = norm(row["answer"])
    correct = a == key
    expected = set(row["evidence"] or [0])
    joint = correct and valid and set(map(int, e.split(","))) == expected
    scores = dict(exact=correct, format=valid, joint=joint)
    if row["kind"] == "claim":
        match = re.match(r"^(supported|refuted|unknown)\b", a)
        label = match[1] if match else ""
        alt = re.fullmatch(
            r"(supported|refuted|unknown)\s*[,|:]\s*([\d,\s\[\]]+)", norm(line)
        )
        scores.update(
            label=label == key,
            zero=(label == key or (a == "0" and key == "unknown")),
            flex_joint=bool(
                alt
                and alt[1] == key
                and set(map(int, re.findall(r"\d+", alt[2]))) == expected
            ),
        )
    return scores


def interval(pairs):
    rng = random.Random(81)

    def diff(v):
        return round(100 * sum(a for a, b in v) / sum(b for a, b in v), 3)

    points = [(sum(d), len(d)) for d in pairs.values()]
    sims = sorted(diff(rng.choices(points, k=len(points))) for _ in range(5000))
    return [diff(points), sims[125], sims[4874]]


def main(files):
    gold = read(Path(__file__).with_name("gold.jsonl"))
    results = {}
    metrics = {}
    for f in files:
        pred = read(f)
        if pred.keys() != gold.keys():
            raise ValueError("ID mismatch")
        name = Path(f).stem
        if name in results:
            raise ValueError("duplicate model")
        groups = collections.defaultdict(collections.Counter)
        results[name] = {}
        for i, x in gold.items():
            scores = compute(x, pred[i]["response"])
            results[name][i] = scores
            for k in [
                "all",
                x["domain"],
                x["scope"],
                x["kind"],
                x["scope"] + "_" + x["kind"],
            ] + ([x["answer"]] if x["kind"] == "claim" else []):
                groups[k].update(
                    n=1,
                    **{
                        a: int(b)
                        for a, b in scores.items()
                        if a in ("exact", "joint", "format")
                        or k
                        in (
                            "claim",
                            "linked_claim",
                            "adjacent_claim",
                            "supported",
                            "refuted",
                            "unknown",
                        )
                    },
                )
        metrics[name] = groups
    contrasts = {}
    target = next(reversed(results))
    for m in list(results)[:-1]:
        for metric in ["label", "zero"]:
            pairs = collections.defaultdict(list)
            for i, x in gold.items():
                if x["scope"] == "linked" and x["kind"] == "claim":
                    pairs[x["doi"]].append(
                        results[target][i][metric] - results[m][i][metric]
                    )
            contrasts[f"{target}-{m}_{metric}"] = interval(pairs)
    print(
        json.dumps(dict(counts=metrics, linked_claim_delta_pp_ci95=contrasts), indent=2)
    )


if __name__ == "__main__":
    main(sys.argv[1:])
