"""Offline integrity and score regression checks from the repository root."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys

def verify(folder, manifest):
    for line in Path(manifest).read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        path = Path(folder) / filename
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")
        print("OK", path)

if __name__ == "__main__":
    verify("data", "data/SHA256SUMS")
    verify(".", "evaluation/SHA256SUMS")
    files = [f"results/{name}.jsonl" for name in ("base", "v1", "r2", "v2")]
    measured = subprocess.check_output([sys.executable, "evaluation/score.py", *files])
    if json.loads(measured) != json.loads(Path("results/metrics.json").read_text()):
        raise ValueError("Benchmark regression")
    print("OK: four-model scores and paired intervals")
