#!/usr/bin/env python3
"""Summarize paired benchmark run with strict completeness and alignment checks."""

import collections
import json
import pathlib

EXPECTED_K = 2


def summarize(path: pathlib.Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    by_arm = {"alpha": collections.defaultdict(list), "beta": collections.defaultdict(list)}
    for r in rows:
        key = (r["arm"], r["task_id"], r["rollout_index"])
        if key in seen:
            raise ValueError(f"Duplicate rollout key: {key}")
        seen.add(key)
        by_arm[r["arm"]][r["task_id"]].append(r["reward"] >= 1.0)

    if set(by_arm["alpha"].keys()) != set(by_arm["beta"].keys()):
        raise ValueError("Task-ID sets do not match between alpha and beta")
    for arm, tasks in by_arm.items():
        bad = {t: len(v) for t, v in tasks.items() if len(v) != EXPECTED_K}
        if bad:
            raise ValueError(f"{arm}: incomplete/non-uniform k: {bad}")

    out = {}
    for arm, tasks in by_arm.items():
        all_vals = [x for v in tasks.values() for x in v]
        any_pass = sum(1 for v in tasks.values() if any(v))
        out[arm] = {
            "n_rollouts": len(all_vals),
            "n_tasks_paired": len(tasks),
            "pass_at_1": sum(all_vals) / len(all_vals),
            "pass_at_2": any_pass / len(tasks),
        }
    out["delta_beta_minus_alpha_pp"] = 100.0 * (
        out["beta"]["pass_at_1"] - out["alpha"]["pass_at_1"]
    )
    return out


if __name__ == "__main__":
    print(json.dumps(summarize(pathlib.Path("evidence/rollouts.jsonl")), indent=2))
