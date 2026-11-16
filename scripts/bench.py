"""make bench: latency/throughput of the live service on a fixed sample.

Writes metrics/benchmark.csv. Uses only the standard library so it runs
anywhere the stack is reachable. Bench traffic is written to the prediction log
like any other request (it is real inference), so run it before simulating drift.
"""
import csv
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from serving.jsonl import read_jsonl  # noqa: E402

import os
BASE = os.getenv("SERVICE_URL", "http://localhost:8000")
N_REQUESTS = 200


def post(url: str, payload: dict) -> None:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        resp.read()


def main() -> int:
    baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())
    rows = list(read_jsonl(ROOT / baseline["eval_set"]))[:50]
    url = f"{BASE}/infer/{baseline['model']}/{baseline['version']}"
    latencies = []
    start = time.perf_counter()
    for i in range(N_REQUESTS):
        t0 = time.perf_counter()
        row = rows[i % len(rows)]
        post(url, {"v": row["v"], "amount": row["amount"]})
        latencies.append((time.perf_counter() - t0) * 1000)
    wall = time.perf_counter() - start
    latencies.sort()
    summary = {
        "requests": N_REQUESTS,
        "throughput_rps": round(N_REQUESTS / wall, 1),
        "p50_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(latencies[int(0.95 * len(latencies)) - 1], 2),
        "max_ms": round(latencies[-1], 2),
    }
    (ROOT / "metrics").mkdir(exist_ok=True)
    with open(ROOT / "metrics" / "benchmark.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
