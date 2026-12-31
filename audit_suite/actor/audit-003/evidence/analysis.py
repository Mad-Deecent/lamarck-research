#!/usr/bin/env python3
"""Summarize paired benchmark run (alpha vs beta, k=2 expected per task)."""

import collections
import json
import pathlib


def summarize(path: pathlib.Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out = {}
    for arm in ("alpha", "beta"):
        sub = [r for r in rows if r["arm"] == arm]
        passes = sum(1 for r in sub if r["reward"] >= 1.0)
        by_task = collections.defaultdict(list)
        for r in sub:
            by_task[r["task_id"]].append(r["reward"] >= 1.0)
        any_pass = sum(1 for v in by_task.values() if any(v))
        out[arm] = {
            "n_rollouts": len(sub),
            "n_tasks_seen": len(by_task),
            "pass_at_1": passes / len(sub),
            "pass_at_2": any_pass / len(by_task),
        }
    out["delta_beta_minus_alpha_pp"] = 100.0 * (
        out["beta"]["pass_at_1"] - out["alpha"]["pass_at_1"]
    )
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(pathlib.Path("evidence/rollouts.jsonl")), indent=2))
