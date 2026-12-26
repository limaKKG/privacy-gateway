"""Measure throughput and greedy decoding agreement on matched completed inputs."""

import json
import sys
from pathlib import Path


def compare(serial, batch):
    def records(path):
        rows = [
            json.loads(line)
            for line in (path / "predictions.partial.jsonl").read_text().splitlines()
        ]
        by_id = {row["id"]: row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError("duplicate IDs")
        return by_id

    a, b = records(serial), records(batch)
    common = sorted(
        k for k in a.keys() & b.keys() if b[k].get("batch_size") and a[k].get("input_tokens")
    )
    if not common:
        raise ValueError("no completed comparable inputs")
    t1 = sum(a[k]["latency_ms"] for k in common)
    t2 = sum(b[k]["batch_generation_ms"] / b[k]["batch_size"] for k in common)

    def changed(key):
        return sum(a[k].get(key) != b[k].get(key) for k in common)

    return dict(
        serial_rows=len(a),
        batch_rows=len(b),
        matched=len(common),
        changed_spans=changed("spans"),
        changed_text=changed("completion"),
        changed_errors=changed("parse_error"),
        serial_mean_ms=t1 / len(common),
        amortized_batch_generation_ms=t2 / len(common),
        estimated_throughput_ratio=t1 / t2,
        scope="serial end-to-end vs amortized generation on matched completed inputs, excludes model loading",
    )


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
