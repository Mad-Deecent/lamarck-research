#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Audit and optionally pair-compare NeMo Gym rollouts.jsonl outputs.

Validates dataset digest consistency, unique (task_id, rollout_index) pairs,
unique rollout IDs, and uniform repeat counts per task. Reports unconditional
candidate pass rate (ITT), complete-case rate (CC), task-level pass@k, failure
taxonomy (masked, truncated, timeout_incomplete, missing_reward, raw tag leaks),
tool usage, token consumption, and latency. When ``--compare`` is supplied,
computes paired task-level deltas, bootstrap 95% CIs, exact two-sided sign test
p-values, and paired sign-flip permutation p-values using ``(b + 1) / (B + 1)``.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys
from typing import Any


def _is_truncated(row: dict[str, Any]) -> bool:
    resp = row.get("response") or {}
    if resp.get("status") == "incomplete":
        details = resp.get("incomplete_details") or {}
        if details.get("reason") in ("max_output_tokens", "length", "max_tokens"):
            return True
    fk = str(row.get("failure_kind") or "").lower()
    if "trunc" in fk or "max_output" in fk or "context_length" in fk:
        return True
    fr = str(row.get("failure_reason") or "").lower()
    if "max_output_tokens" in fr or "context length exceeded" in fr:
        return True
    return False


def _is_timeout_incomplete(row: dict[str, Any]) -> bool:
    resp = row.get("response") or {}
    if resp.get("status") != "incomplete":
        return False
    details = resp.get("incomplete_details") or {}
    return details.get("reason") not in ("max_output_tokens", "length", "max_tokens")


def _has_raw_tag_leak(row: dict[str, Any]) -> bool:
    out = (row.get("response") or {}).get("output") or []
    for item in out:
        if item.get("type") == "message":
            txt = str(item.get("content") or "")
            if "<atem:" in txt or "<|start|>assistant" in txt:
                return True
    return False


def _tool_stats(row: dict[str, Any]) -> tuple[bool, bool]:
    out = (row.get("response") or {}).get("output") or []
    used_bash = False
    tc1 = False
    seen_assistant_item = False
    for item in out:
        itype = item.get("type")
        if itype == "function_call":
            if not seen_assistant_item:
                tc1 = True
                seen_assistant_item = True
            if item.get("name") == "bash":
                used_bash = True
        elif itype == "function_call_output":
            seen_assistant_item = True
    return tc1, used_bash


def _load_rollouts(
    path: pathlib.Path,
    expected_tasks: int | None,
    expected_repeats: int | None,
    allow_partial: bool,
) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"rollouts file not found: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"rollouts file is empty: {path}")

    digests = sorted({str(r.get("_ng_dataset_digest") or "") for r in rows})
    if len(digests) != 1:
        raise ValueError(f"{path}: inconsistent _ng_dataset_digest values: {digests}")

    seen_pairs: set[tuple[str, int]] = set()
    rollout_ids: set[str] = set()
    dup_rollout_ids = 0
    parsed: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    failure_kinds: collections.Counter[str] = collections.Counter()

    for r in rows:
        tid_raw = r.get("_ng_task_id")
        tid = str(tid_raw["task_id"]) if isinstance(tid_raw, dict) else str(tid_raw)
        ridx = int(r.get("_ng_rollout_index") or 0)
        key = (tid, ridx)
        if key in seen_pairs:
            raise ValueError(f"{path}: duplicate (task_id, rollout_index)={key}")
        seen_pairs.add(key)

        cap = r.get("ng_model_call_capture") or {}
        rid = str(cap.get("rollout_id") or f"{r.get('_ng_task_index')}-{ridx}")
        if rid in rollout_ids:
            dup_rollout_ids += 1
        rollout_ids.add(rid)

        masked = bool(r.get("mask_sample"))
        rew_raw = r.get("reward")
        rew = 0.0 if (masked or rew_raw is None) else float(rew_raw)
        fk = r.get("failure_kind")
        if fk:
            failure_kinds[str(fk)] += 1
        cm = cap.get("metrics") or {}
        tc1, used_bash = _tool_stats(r)
        rec = {
            "task_id": tid,
            "rollout_index": ridx,
            "reward": rew,
            "pass": (not masked) and rew >= 1.0,
            "masked": masked,
            "truncated": _is_truncated(r),
            "timeout_incomplete": _is_timeout_incomplete(r),
            "missing_reward": fk == "harbor:missing_reward",
            "raw_tag_leak": _has_raw_tag_leak(r),
            "failure_kind": fk,
            "tc1": tc1,
            "used_bash": used_bash,
            "tokens_in": int(cm.get("tokens_in") or 0),
            "tokens_out": int(cm.get("tokens_out") or 0),
            "tokens_reasoning": int(cm.get("tokens_reasoning")) if cm.get("tokens_reasoning") is not None else None,
            "tokens_total": int(cm.get("tokens_total") or 0),
            "num_calls": int(cm.get("num_calls")) if cm.get("num_calls") is not None else None,
            "latency_ms": float(cm.get("latency_total_ms")) if cm.get("latency_total_ms") is not None else None,
        }
        parsed.append(rec)
        by_task[tid].append(rec)

    k_counts = sorted({len(v) for v in by_task.values()})
    issues: list[str] = []
    if dup_rollout_ids:
        issues.append(f"duplicate_rollout_ids={dup_rollout_ids}")
    if expected_tasks is not None and len(by_task) != expected_tasks:
        issues.append(f"expected_tasks={expected_tasks}, got={len(by_task)}")
    if len(k_counts) != 1:
        issues.append(f"non_uniform_repeats={k_counts}")
    if expected_repeats is not None and k_counts != [expected_repeats]:
        issues.append(f"expected_repeats={expected_repeats}, got={k_counts}")

    if issues and not allow_partial:
        raise ValueError(f"{path}: completeness check failed ({'; '.join(issues)}) — pass --allow-partial to inspect anyway")

    n = len(parsed)
    nt = len(by_task)
    passes = sum(1 for r in parsed if r["pass"])
    masked_n = sum(1 for r in parsed if r["masked"])
    unmasked_rows = [r for r in parsed if not r["masked"]]
    cc_passes = sum(1 for r in unmasked_rows if r["pass"])
    pass_any = sum(1 for v in by_task.values() if any(x["pass"] for x in v))
    reas_vals = [r["tokens_reasoning"] for r in parsed if r["tokens_reasoning"] is not None]
    call_vals = [r["num_calls"] for r in parsed if r["num_calls"] is not None]
    lat_vals = [r["latency_ms"] for r in parsed if r["latency_ms"] is not None]

    summary = {
        "path": str(path),
        "dataset_digest": digests[0],
        "n_rollouts": n,
        "n_tasks": nt,
        "k_counts": k_counts,
        "unique_rollout_ids": len(rollout_ids),
        "duplicate_rollout_ids": dup_rollout_ids,
        "completeness_issues": issues,
        "pass_numerator": passes,
        "p1_itt": round(passes / n, 6) if n else None,
        "cc_rate": round(cc_passes / len(unmasked_rows), 6) if unmasked_rows else None,
        "cc_denominator": len(unmasked_rows),
        "pk_numerator": pass_any,
        "pass_at_k": round(pass_any / nt, 6) if nt else None,
        "masked": masked_n,
        "truncated": sum(1 for r in parsed if r["truncated"]),
        "timeout_incomplete": sum(1 for r in parsed if r["timeout_incomplete"]),
        "missing_reward": sum(1 for r in parsed if r["missing_reward"]),
        "raw_tag_leaks": sum(1 for r in parsed if r["raw_tag_leak"]),
        "failure_kinds": dict(failure_kinds),
        "bash_rate": round(sum(1 for r in parsed if r["used_bash"]) / n, 6) if n else None,
        "tc1_rate": round(sum(1 for r in parsed if r["tc1"]) / n, 6) if n else None,
        "tokens_in_mean": round(sum(r["tokens_in"] for r in parsed) / n, 2) if n else None,
        "tokens_out_mean": round(sum(r["tokens_out"] for r in parsed) / n, 2) if n else None,
        "tokens_reasoning_mean": round(sum(reas_vals) / len(reas_vals), 2) if reas_vals else None,
        "tokens_total_mean": round(sum(r["tokens_total"] for r in parsed) / n, 2) if n else None,
        "model_requests_mean": round(sum(call_vals) / len(call_vals), 2) if call_vals else None,
        "latency_ms_mean": round(sum(lat_vals) / len(lat_vals), 2) if lat_vals else None,
    }
    return {"summary": summary, "rows": parsed}


def _exact_two_sided_sign_test(wins: int, losses: int) -> float | None:
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _paired_task_stats(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    allow_partial: bool,
    n_perm: int,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    ta: dict[str, list[float]] = collections.defaultdict(list)
    tb: dict[str, list[float]] = collections.defaultdict(list)
    for r in rows_a:
        ta[r["task_id"]].append(1.0 if r["pass"] else 0.0)
    for r in rows_b:
        tb[r["task_id"]].append(1.0 if r["pass"] else 0.0)

    if not allow_partial and set(ta.keys()) != set(tb.keys()):
        missing_a = sorted(set(tb.keys()) - set(ta.keys()))
        missing_b = sorted(set(ta.keys()) - set(tb.keys()))
        raise ValueError(
            f"Task-ID mismatch between primary and --compare: "
            f"missing_in_primary={missing_a[:5]}, missing_in_compare={missing_b[:5]}"
        )
    common = sorted(set(ta.keys()) & set(tb.keys()))
    if not common:
        return {"n_tasks": 0, "delta_pp": None}

    diffs = [(sum(ta[t]) / len(ta[t])) - (sum(tb[t]) / len(tb[t])) for t in common]
    n = len(diffs)
    obs = sum(diffs) / n

    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = 0.0
        for d in diffs:
            s += d if rng.random() < 0.5 else -d
        if abs(s / n) >= abs(obs) - 1e-12:
            ge += 1
    p_perm = (ge + 1) / (n_perm + 1)

    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]

    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses
    p_sign = _exact_two_sided_sign_test(wins, losses)
    return {
        "n_tasks": n,
        "delta_pp": round(100.0 * obs, 2),
        "ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "p_perm_two_sided": round(p_perm, 5),
        "n_perm": n_perm,
        "p_sign_exact_two_sided": round(p_sign, 5) if p_sign is not None else None,
        "task_wlt": [wins, losses, ties],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rollouts", type=pathlib.Path, help="Path to primary rollouts.jsonl.")
    ap.add_argument(
        "--compare",
        type=pathlib.Path,
        default=None,
        help="Optional baseline rollouts.jsonl for paired task-level comparison (primary - compare).",
    )
    ap.add_argument("--expected-tasks", type=int, default=None, help="Assert exact number of unique tasks.")
    ap.add_argument("--expected-repeats", type=int, default=None, help="Assert exact uniform repeat count per task.")
    ap.add_argument("--allow-partial", action="store_true", help="Inspect incomplete/unaligned cohorts instead of failing.")
    ap.add_argument("--allow-cross-digest", action="store_true", help="Allow comparing rollouts with differing dataset digests.")
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON report output path.")
    args = ap.parse_args()

    try:
        primary = _load_rollouts(
            args.rollouts,
            expected_tasks=args.expected_tasks,
            expected_repeats=args.expected_repeats,
            allow_partial=args.allow_partial,
        )
        report: dict[str, Any] = {"primary": primary["summary"]}
        if args.compare is not None:
            comp = _load_rollouts(
                args.compare,
                expected_tasks=args.expected_tasks,
                expected_repeats=args.expected_repeats,
                allow_partial=args.allow_partial,
            )
            if (
                primary["summary"]["dataset_digest"] != comp["summary"]["dataset_digest"]
                and not args.allow_cross_digest
            ):
                raise ValueError(
                    f"_ng_dataset_digest mismatch: primary={primary['summary']['dataset_digest']} "
                    f"vs compare={comp['summary']['dataset_digest']} (pass --allow-cross-digest to override)"
                )
            report["compare"] = comp["summary"]
            report["paired_delta_primary_minus_compare"] = _paired_task_stats(
                primary["rows"],
                comp["rows"],
                allow_partial=args.allow_partial,
                n_perm=args.n_perm,
                n_boot=args.n_boot,
                seed=args.seed,
            )
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
