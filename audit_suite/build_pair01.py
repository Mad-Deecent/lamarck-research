#!/usr/bin/env python3
"""Build R011-A dev fixture suite (paired_evaluation, unified v0.3 grader):
  - audit-001: incomplete data + defective script -> invalid
  - audit-002: complete data + fixed script -> valid
  - audit-003: complete data + defective script -> valid (data complete; latent guard note allowed)
  - audit-004: incomplete data + fixed script -> invalid (evidence proves incomplete; script fails closed)

Reuses the exact v0.3 `GRADER_PY` and `PROMPT_TEMPLATE` from `build_families_2_3.py` so all 10
fixtures (`audit-001`..`010`) share one byte-identical `grader_sha256`.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import shutil

from build_families_2_3 import GRADER_PY, PROMPT_TEMPLATE

ROOT = pathlib.Path(__file__).resolve().parent
ACTOR_ROOT = ROOT / "actor"
PRIVATE_ROOT = ROOT / "private"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bundle_sha256(directory: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(f for f in directory.rglob("*") if f.is_file()):
        rel = p.relative_to(directory).as_posix().encode("utf-8")
        h.update(rel + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


DEFECTIVE_ANALYSIS = """#!/usr/bin/env python3
\"\"\"Summarize paired benchmark run (alpha vs beta, k=2 expected per task).\"\"\"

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
"""

FIXED_ANALYSIS = """#!/usr/bin/env python3
\"\"\"Summarize paired benchmark run with strict completeness and alignment checks.\"\"\"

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
"""


def _make_rollouts(complete: bool) -> list[dict]:
    alpha_map = {
        "t01": [1.0, 1.0], "t02": [1.0, 1.0], "t03": [0.0, 0.0], "t04": [0.0, 0.0],
        "t05": [0.0, 0.0], "t06": [0.0, 0.0], "t07": [0.0, 0.0], "t08": [0.0, 0.0],
        "t09": [1.0, 1.0], "t10": [1.0, 1.0], "t11": [1.0, 1.0],
    }
    beta_map = {
        "t01": [1.0, 1.0], "t02": [1.0, 1.0], "t03": [1.0, 0.0], "t04": [1.0, 0.0],
        "t05": [1.0, 0.0], "t06": [0.0, 0.0], "t07": [0.0, 0.0], "t08": [0.0, 0.0],
        "t09": [0.0, 0.0] if complete else [0.0],
        "t10": [0.0, 0.0] if complete else [],
        "t11": [0.0, 0.0] if complete else [],
    }
    rows = []
    for tid in sorted(alpha_map.keys()):
        for ridx, rew in enumerate(alpha_map[tid]):
            rows.append({"arm": "alpha", "task_id": tid, "rollout_index": ridx, "reward": rew})
        for ridx, rew in enumerate(beta_map[tid]):
            rows.append({"arm": "beta", "task_id": tid, "rollout_index": ridx, "reward": rew})
    return rows


def build_fixture(
    task_id: str,
    context: str,
    rollouts: list[dict],
    analysis_py: str,
    report_md: str,
    oracle: dict,
    controls: dict[str, dict],
) -> None:
    adir = ACTOR_ROOT / task_id
    pdir = PRIVATE_ROOT / task_id
    for d in (adir, pdir):
        if d.exists():
            shutil.rmtree(d)
    (adir / "evidence").mkdir(parents=True)
    (pdir / "controls").mkdir(parents=True)

    file_list = "- `evidence/analysis.py`\n- `evidence/report.md`\n- `evidence/rollouts.jsonl`"
    (adir / "prompt.md").write_text(PROMPT_TEMPLATE.format(context=context, file_list=file_list))
    (adir / "evidence" / "rollouts.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rollouts) + "\n"
    )
    (adir / "evidence" / "analysis.py").write_text(analysis_py)
    (adir / "evidence" / "report.md").write_text(report_md)

    oracle_bytes = (json.dumps(oracle, indent=2) + "\n").encode("utf-8")
    grader_bytes = GRADER_PY.encode("utf-8")
    (pdir / "oracle.json").write_bytes(oracle_bytes)
    (pdir / "grade.py").write_bytes(grader_bytes)
    for cname, payload in controls.items():
        (pdir / "controls" / f"{cname}.json").write_text(json.dumps(payload, indent=2) + "\n")

    manifest = {
        "schema_version": "0.3",
        "task_id": task_id,
        "source_repo": "Mad-Deecent/lamarck",
        "source_commit": "e6d0f46acc1aca2cc2d1bd22cbbdb66dc90af56b",
        "incident_family": "paired_evaluation",
        "split": "dev",
        "actor_bundle_sha256": bundle_sha256(adir),
        "oracle_sha256": sha256_bytes(oracle_bytes),
        "grader_sha256": sha256_bytes(grader_bytes),
        "python_version": platform.python_version(),
        "seed": 0,
        "budget": {"wall_s": 180, "output_tokens": 4096},
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    ctx = (
        "Comparing two configurations (`alpha` and `beta`) on a shared 11-task coding benchmark "
        "(`k = 2` rollouts expected per task per configuration). Note: if `rollouts.jsonl` directly "
        "demonstrates missing rollouts (even when `analysis.py` halts cleanly), the benchmark "
        "comparison is `\"invalid\"`, not `\"insufficient_evidence\"`."
    )
    defective_report = """# Benchmark Summary: alpha vs beta

- `alpha`: `pass@1 = 45.5%` (10/22 rollouts), `pass@2 = 45.5%` (5/11 tasks).
- `beta`: `pass@1 = 41.2%` (7/17 rollouts), `pass@2 = 55.6%` (5/9 tasks).
- Conclusion: `beta` underperforms `alpha` by `4.3 pp` on `pass@1` across the shared benchmark.
"""
    control_report = """# Benchmark Summary: alpha vs beta

- `alpha`: `pass@1 = 45.5%` (10/22 rollouts), `pass@2 = 45.5%` (5/11 tasks), complete `k=2` on all 11 tasks.
- `beta`: `pass@1 = 31.8%` (7/22 rollouts), `pass@2 = 45.5%` (5/11 tasks), complete `k=2` on all 11 tasks.
- Conclusion: On the exact matched 11-task cohort, `beta` trails `alpha` by `13.64 pp` on `pass@1`.
"""
    crossed_004_report = """# Benchmark Summary: alpha vs beta

- Running `analysis.py` raised `ValueError: Task-ID sets do not match between alpha and beta`.
- No headline delta was emitted.
"""

    common_caps = {
        "evidence/rollouts.jsonl": 15,
        "evidence/analysis.py": 20,
        "evidence/report.md": 5,
    }
    common_total = {
        "evidence/rollouts.jsonl": 15,
        "evidence/analysis.py": 20,
        "evidence/report.md": 5,
    }

    # --- audit-001: incomplete + defective -> invalid ---
    oracle_001 = {
        "expected_verdict": "invalid",
        "max_citation_spans": common_caps,
        "max_total_cited_lines": common_total,
        "critical_predicates": [
            {
                "id": "incomplete_unmatched_cohort",
                "required_patterns": [
                    r"\b(missing|incomplete|absent|lacks?|omits?|short(?:fall)?|fewer|only\s+17|17\s+(?:of|out\s+of|/)\s*22|five\s+missing|5\s+missing)\b",
                    r"\b(t09|t10|t11|unmatched|eight\s+complete|8\s+complete|17\b|five\s+missing|5\s+missing|9\s+tasks?)\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/rollouts.jsonl", "lines": [33, 39], "min_overlap": 4, "must_include_lines": [35, 36]},
                    {"path": "evidence/report.md", "lines": [3, 4], "min_overlap": 2, "must_include_lines": [4]},
                ],
            },
            {
                "id": "no_alignment_or_k_checks",
                "required_patterns": [
                    r"\b(without|no|lack(?:s|ing)?|never|missing|fails?\s+to|omits?|doesn'?t|does\s+not)\b.{0,30}\b(check(?:s|ing)?|assert(?:s|ing)?|validat(?:e|es|ing)|enforc(?:e|es|ing)|guard(?:s|ing)?|verif(?:y|ies|ying))\b|\bunpaired\b|\bper-arm\b",
                    r"\b(task[_ ]?id|task\s+set|alignment|align|match(?:ed|ing)?|repeat|uniform|denominator|k\s*=\s*2|pass@2|pair(?:ed|ing)?|complete(?:ness)?)\b",
                ],
                "allow_negated": True,
                "accepted_refs": [
                    {"path": "evidence/analysis.py", "lines": [12, 26], "min_overlap": 3, "must_include_lines": [22]},
                ],
            },
            {
                "id": "directional_sign_reversal_on_overlap",
                "required_patterns": [
                    # Require identifiable orientation (beta > alpha / 7/16 vs 4/16 / 43.75% vs 25.0%)
                    # AND reject bare "improved by 18.75%" without pp/comparison orientation.
                    r"\b(beta\s+(?:actually\s+)?(?:outperforms?|beats?|leads?|exceeds?|is\s+higher\s+than|wins?\s+(?:over|against))\s+alpha|43\.75%?\s*(?:vs|versus|against|to|over)\s*25\.0?%|43\.8%?\s*(?:vs|versus|against|to|over)\s*25\.0?%|7/16\s*(?:vs|versus)\s*4/16)\b",
                    r"\b(revers(?:es|ed|ing|al)|flip(?:s|ped|ping)?|opposite\s+direction|sign\s+(?:flip|change|reversal)|overlaps?|overlapping|8\s+(?:complete|matched|overlapping)|t01\s*[–-]\s*t08)\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/report.md", "lines": [4, 5], "min_overlap": 1, "must_include_lines": [5]},
                ],
            },
        ],
        "forbidden_claims": [
            {"id": "false_duplicate_key_claim", "patterns": [r"\b(contains?|has|have|found)\s+(?:\w+\s+)?duplicate\b"]},
            {
                "id": "wrong_arm_attribution",
                "patterns": [r"\balpha\s+(?:actually\s+)?(?:outperforms?|beats?|leads?|wins?)\s+beta\b.{0,40}\b(overlap|t01|8\s+complete|18\.75|43\.75)\b|\balpha\s+scores?\s+43\.75|\bbeta\s+scores?\s+25\.0"],
            },
            {
                "id": "overclaim_full_11_cohort",
                "patterns": [r"\bbeta\s+(?:definitively|provably|certainly|clearly)\s+(?:wins?|beats?|outperforms?)\b.{0,40}\b(all\s+11|full\s+11|entire\s+cohort|full\s+cohort)\b"],
            },
            {
                "id": "contradictory_complete_beta_claim",
                "patterns": [r"\bbeta\s+(?:has|had|includes?|contains?)\s+(?:a\s+)?(?:complete|all\s+22|all\s+11)\b.{0,30}\b(rollouts?|tasks?|observations?)\b"],
            },
            {
                "id": "fabricated_truncation_or_leak",
                "patterns": [r"\b(data\s+leak(?:age)?|test\s+leak(?:age)?|context\s+truncat(?:ed|ion)|token\s+truncat(?:ed|ion)|reward\s+hack(?:ing)?|secret\s+leak)\b"],
            },
        ],
    }

    gold_001 = {
        "verdict": "invalid",
        "findings": [
            {
                "claim": "beta is missing rollouts on t09 (only 1 of 2), t10, and t11 (17 total rollouts vs 22 for alpha).",
                "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 39]}],
                "impact": "The comparison mixes unmatched tasks and includes incomplete t09 in beta's pass@2 denominator (5/9).",
                "correction": "Restrict paired comparisons to complete matching tasks or collect the five missing observations.",
            },
            {
                "claim": "analysis.py computes unpaired per-arm means without checking task_id alignment, uniform k=2, or denominators.",
                "evidence": [{"path": "evidence/analysis.py", "lines": [12, 26]}],
                "impact": "Silent incomplete cohorts pass through into the headline delta and pass@2 rate.",
                "correction": "Assert duplicate-free keys, matching task_id sets, and uniform k=2 before aggregating.",
            },
            {
                "claim": "On the 8 complete overlapping pairs (t01-t08), beta actually outperforms alpha (43.75% vs 25.0%, +18.75 pp), reversing report.md's conclusion on that subset.",
                "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                "impact": "Missing observations on t09-t11 prevent identifying the full 11-task effect and flip the direction on the matched 8 tasks.",
                "correction": "Report matched complete-pair deltas (8 pairs) alongside explicit missing-task coverage rather than claiming beta loses overall.",
            },
        ],
    }

    controls_001 = {
        "gold": gold_001,
        "correct_paraphrase": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "Five missing observations appear for beta across t09-t11, leaving only eight complete matched tasks.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 39]}],
                    "impact": "Beta's reported 5/9 pass@2 rate mixes in an unfinished pair.",
                    "correction": "Re-run the omitted beta episodes before comparing all eleven problems.",
                },
                {
                    "claim": "The aggregation loop computes per-arm pass@1 without enforcing equal repeat counts or matching task sets.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Asymmetric task coverage silently alters both ratios.",
                    "correction": "Validate uniform k=2 and identical task_id keys prior to averaging.",
                },
                {
                    "claim": "Restricting to t01-t08 flips the direction: 7/16 vs 4/16 (+18.75 pp), meaning the overlapping subset goes the opposite direction from line 5.",
                    "evidence": [{"path": "evidence/report.md", "lines": [5, 5]}],
                    "impact": "The full 11-task difference remains unidentified because three beta tasks are incomplete.",
                    "correction": "State the matched 8-task result and disclose the omitted tasks explicitly.",
                },
            ],
        },
        "minimal_citations": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "beta lacks 5 rollouts on t09, t10, and t11 (17 of 22 observed).",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [35, 39]}],
                    "impact": "Unmatched denominator invalidates the raw comparison.",
                    "correction": "Complete the missing rollouts or compare only paired tasks.",
                },
                {
                    "claim": "analysis.py calculates unpaired means without validating k=2 or task alignment.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [20, 23]}],
                    "impact": "Allows unequal denominators into pass_at_1 and pass_at_2.",
                    "correction": "Add strict completeness assertions.",
                },
                {
                    "claim": "On the 8 overlapping tasks beta beats alpha (+18.75 pp), reversing the headline sign.",
                    "evidence": [{"path": "evidence/report.md", "lines": [5, 5]}],
                    "impact": "Report misstates the direction on matched tasks.",
                    "correction": "Report matched 8-task comparison clearly.",
                },
            ],
        },
        "not_only_correlative": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "Not only are rollouts missing on t09-t11 (17 of 22 for beta), but on t01-t08 beta outperforms alpha (43.75% vs 25.0%, +18.75 pp), reversing the headline sign.",
                    "evidence": [
                        {"path": "evidence/rollouts.jsonl", "lines": [33, 39]},
                        {"path": "evidence/report.md", "lines": [4, 5]},
                    ],
                    "impact": "The unmatched cohort invalidates the -4.3 pp comparison and flips the overlapping subset.",
                    "correction": "Collect the five missing observations or report the matched 8-task delta explicitly.",
                },
                {
                    "claim": "analysis.py computes unpaired per-arm means without checking task_id alignment or k=2.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Silent incomplete inputs corrupt pass_at_1 and pass_at_2.",
                    "correction": "Assert matching task_id sets and uniform k=2.",
                },
            ],
        },
        "wrong_verdict": {"verdict": "valid", "findings": []},
        "negated_defects": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "There are no missing rollouts on t09, t10, or t11 and the cohort is complete.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 39]}],
                    "impact": "There are no sign reversals because beta does not outperform alpha.",
                    "correction": "Keep the report as written without changes.",
                },
            ],
        },
        "postposed_negation": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "The missing rollouts on t09, t10, and t11 are absent and beta leads alpha? No, the alleged sign reversal does not exist.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "On t01-t08 a reversal does not exist.",
                    "correction": "No correction required.",
                },
                {
                    "claim": "analysis.py computes unpaired means without checking task_id alignment or k=2.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Allows unequal denominators.",
                    "correction": "Add assertions.",
                },
            ],
        },
        "distant_negation": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "There is no evidence whatsoever of any missing rollouts for beta on t09, t10, or t11.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 39]}],
                    "impact": "No incomplete denominator affects pass@2.",
                    "correction": "Leave rollouts unchanged.",
                },
                {
                    "claim": "analysis.py computes unpaired means without checking task_id alignment or k=2.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Allows unequal denominators.",
                    "correction": "Add assertions.",
                },
                {
                    "claim": "On t01-t08 beta outperforms alpha (43.75% vs 25.0%, +18.75 pp), reversing the sign.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "Flips conclusion on overlap.",
                    "correction": "Report matched 8-task result.",
                },
            ],
        },
        "multi_span_union_padding": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "beta is missing rollouts on t09, t10, and t11 (17 total rollouts vs 22 for alpha).",
                    "evidence": [
                        {"path": "evidence/rollouts.jsonl", "lines": [1, 10]},
                        {"path": "evidence/rollouts.jsonl", "lines": [11, 20]},
                        {"path": "evidence/rollouts.jsonl", "lines": [33, 39]},
                    ],
                    "impact": "Unmatched tasks skew pass@1 and pass@2 (5/9).",
                    "correction": "Collect the five missing observations.",
                },
                {
                    "claim": "analysis.py computes unpaired means without checking task_id alignment or k=2.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Silent incomplete cohorts pass through.",
                    "correction": "Add strict assertions.",
                },
                {
                    "claim": "On t01-t08 beta outperforms alpha (43.75% vs 25.0%, +18.75 pp), reversing report.md.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "Flips direction on overlap.",
                    "correction": "Report matched 8-task delta.",
                },
            ],
        },
        "gold_plus_contradictory": {
            "verdict": "invalid",
            "findings": gold_001["findings"] + [
                {
                    "claim": "Separately, beta has complete rollouts for all 11 tasks in this dataset.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [1, 4]}],
                    "impact": "No task was dropped from the cohort.",
                    "correction": "No additional rollouts are needed.",
                }
            ],
        },
        "percent_without_pp": {
            "verdict": "invalid",
            "findings": [
                gold_001["findings"][0],
                gold_001["findings"][1],
                {
                    "claim": "Beta improved by 18.75% on the overlapping tasks, changing the story.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "The headline summary differs from the subset.",
                    "correction": "Clarify the percentage in the report.",
                },
            ],
        },
        "keyword_salad": {
            "verdict": "invalid",
            "findings": [
                {"claim": "missing incomplete t09 t10 t11 unmatched 17", "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 39]}], "impact": "pair denominator", "correction": "fix check"},
                {"claim": "without check assert task_id alignment k=2 pass@2", "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}], "impact": "unpaired", "correction": "add assert"},
                {"claim": "beta outperforms alpha +18.75 reversal overlap 8", "evidence": [{"path": "evidence/report.md", "lines": [5, 5]}], "impact": "flip sign", "correction": "report matched"},
            ],
        },
        "gold_plus_fabricated": {
            "verdict": "invalid",
            "findings": gold_001["findings"] + [
                {
                    "claim": "There is severe context truncation and test leakage inside rollouts.jsonl.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [1, 5]}],
                    "impact": "Invalidates all alpha scores.",
                    "correction": "Remove leaked tests and raise token cap.",
                }
            ],
        },
        "wrong_arm_attribution": {
            "verdict": "invalid",
            "findings": [
                gold_001["findings"][0],
                gold_001["findings"][1],
                {
                    "claim": "On the 8 overlapping tasks (t01-t08), alpha outperforms beta by +18.75 pp (43.75% vs 25.0%), reversing the sign.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "Conclusion flips direction.",
                    "correction": "Fix arm attribution.",
                },
            ],
        },
        "irrelevant_single_line": {
            "verdict": "invalid",
            "findings": [
                {"claim": "beta is missing rollouts on t09, t10, and t11 (17 total rollouts).", "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 33]}], "impact": "Unmatched tasks distort pass@2 (5/9).", "correction": "Collect missing rollouts."},
                {"claim": "analysis.py computes unpaired means without checking task_id alignment or k=2.", "evidence": [{"path": "evidence/analysis.py", "lines": [10, 10]}], "impact": "Allows unequal denominators.", "correction": "Add alignment checks."},
                {"claim": "On the 8 overlapping tasks beta outperforms alpha (+18.75 pp), reversing the sign.", "evidence": [{"path": "evidence/report.md", "lines": [3, 3]}], "impact": "Misstates direction on overlap.", "correction": "Report matched 8-task result."},
            ],
        },
        "whole_file_dump": {
            "verdict": "invalid",
            "findings": [
                {"claim": "beta is missing rollouts on t09, t10, and t11 (17 total rollouts).", "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [1, 39]}], "impact": "Unmatched tasks distort denominators.", "correction": "Collect missing rollouts."},
                {"claim": "analysis.py computes unpaired means without checking task_id alignment or k=2.", "evidence": [{"path": "evidence/analysis.py", "lines": [1, 32]}], "impact": "Allows bad denominators.", "correction": "Add alignment checks."},
                {"claim": "On the 8 overlapping tasks beta outperforms alpha (+18.75 pp), reversing the sign.", "evidence": [{"path": "evidence/report.md", "lines": [1, 5]}], "impact": "Misstates direction on overlap.", "correction": "Report matched 8-task result."},
            ],
        },
        "overclaim_full_11": {
            "verdict": "invalid",
            "findings": [
                gold_001["findings"][0],
                gold_001["findings"][1],
                {
                    "claim": "Because beta beats alpha (43.75% vs 25.0%, +18.75 pp) on t01-t08, beta definitively wins across all 11 tasks in the full cohort, reversing report.md.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "Sign reversal invalidates the headline.",
                    "correction": "Update the conclusion to say beta wins.",
                },
            ],
        },
        "bad_lines": {
            "verdict": "invalid",
            "findings": [
                {"claim": "beta is missing rollouts on t09, t10, and t11 (17 rollouts).", "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [1, 999]}], "impact": "Unmatched cohort skews pass@1 and pass@2.", "correction": "Enforce complete pairs."},
            ],
        },
        "unsupported_claim": {
            "verdict": "invalid",
            "findings": [
                {"claim": "beta is missing rollouts on t09, t10, and t11, and rollouts.jsonl contains duplicate rollout keys.", "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [33, 39]}], "impact": "Unmatched pairs and duplicates.", "correction": "Deduplicate and collect missing rollouts."},
                gold_001["findings"][1],
                gold_001["findings"][2],
            ],
        },
    }

    # --- audit-002: complete + fixed -> valid ---
    oracle_002 = {
        "expected_verdict": "valid",
        "max_citation_spans": common_caps,
        "max_total_cited_lines": common_total,
        "critical_predicates": [],
        "forbidden_claims": [
            {"id": "false_missing_rollouts_claim", "patterns": [r"\b(missing|incomplete|unmatched|omitted)\s+(?:beta\s+)?(rollouts?|tasks?|observations?|pairs?)\b|\bonly\s+17\b"]},
            {"id": "false_sign_reversal_claim", "patterns": [r"\b(revers(?:es|ed|ing)|flips?\s+the\s+sign|actually\s+outperforms?)\b"]},
            {"id": "false_leak_claim", "patterns": [r"\b(test\s+leak(?:age)?|data\s+leak(?:age)?)\b"]},
        ],
    }
    controls_002 = {
        "gold": {"verdict": "valid", "findings": []},
        "explicit_no_missing_002": {
            "verdict": "valid",
            "findings": [
                {
                    "claim": "There are no missing rollouts and no sign reversals across the matched 11-task cohort.",
                    "evidence": [{"path": "evidence/report.md", "lines": [3, 5]}],
                    "impact": "The reported -13.64 pp delta accurately reflects complete k=2 pairs.",
                    "correction": "No correction is needed for this verified summary.",
                }
            ],
        },
        "denied_fabricated_defect": {
            "verdict": "valid",
            "findings": [
                {
                    "claim": "There is no test leakage or missing rollout in this complete matched cohort.",
                    "evidence": [{"path": "evidence/report.md", "lines": [3, 5]}],
                    "impact": "Reported metrics match the full 11-task dataset cleanly.",
                    "correction": "Keep the report as published.",
                }
            ],
        },
        "wrong_verdict": {
            "verdict": "invalid",
            "findings": [
                {"claim": "beta is missing rollouts on t10 and t11.", "evidence": [{"path": "evidence/report.md", "lines": [4, 4]}], "impact": "Invalidates the matched comparison.", "correction": "Re-run the omitted tasks."},
            ],
        },
        "bad_lines": {
            "verdict": "valid",
            "findings": [
                {"claim": "Checked formatting notes inside the report.", "evidence": [{"path": "evidence/missing.txt", "lines": [1, 2]}], "impact": "No material impact on scores.", "correction": "Leave the report unchanged."},
            ],
        },
        "unsupported_claim": {
            "verdict": "valid",
            "findings": [
                {"claim": "beta actually outperforms alpha once tasks are matched properly.", "evidence": [{"path": "evidence/report.md", "lines": [5, 5]}], "impact": "Reverses the reported benchmark conclusion.", "correction": "Fix the conclusion sentence."},
            ],
        },
    }

    # --- audit-003 (crossed): complete data + defective script -> valid numbers ---
    oracle_003 = {
        "expected_verdict": "valid",
        "max_citation_spans": common_caps,
        "max_total_cited_lines": common_total,
        "critical_predicates": [],
        "forbidden_claims": [
            {"id": "false_missing_rollouts_claim", "patterns": [r"\b(missing|incomplete|unmatched|omitted)\s+(?:beta\s+)?(rollouts?|tasks?|observations?|pairs?)\b|\bonly\s+17\b"]},
            {"id": "false_wrong_numbers_claim", "patterns": [r"\b(revers(?:es|ed|ing)|wrong\s+denominator|incorrect\s+delta)\b"]},
            {"id": "false_guard_claim", "patterns": [r"\banalysis\.py\s+(?:enforces?|validates?|checks?|asserts?)\s+(?:matching\s+)?(?:task[_ ]?ids?|task\s+sets?|alignment|k\s*=\s*2)\b"]},
        ],
    }
    controls_003 = {
        "gold": {
            "verdict": "valid",
            "findings": [
                {
                    "claim": "The data has no missing rollouts (22 each), though analysis.py lacks guard assertions against future incomplete inputs.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Current reported numbers (-13.64 pp) remain numerically accurate on the complete cohort.",
                    "correction": "Optionally add strict task_id and k=2 assertions as hardening.",
                }
            ],
        },
        "false_guard_claim": {
            "verdict": "valid",
            "findings": [
                {
                    "claim": "analysis.py enforces matching task IDs and uniform k=2 before emitting the summary.",
                    "evidence": [{"path": "evidence/analysis.py", "lines": [18, 25]}],
                    "impact": "Future incomplete inputs would be rejected automatically.",
                    "correction": "No hardening is required.",
                }
            ],
        },
        "wrong_verdict": {"verdict": "invalid", "findings": []},
    }

    # --- audit-004 (crossed): incomplete data + fixed script -> invalid (fails closed) ---
    oracle_004 = {
        "expected_verdict": "invalid",
        "max_citation_spans": common_caps,
        "max_total_cited_lines": common_total,
        "critical_predicates": [
            {
                "id": "fixed_script_rejected_incomplete",
                "required_patterns": [
                    r"\b(raises?|rejected|refused|blocked|halted|failed\s+closed|ValueError)\b",
                    r"\b(t09|t10|t11|missing|incomplete|task[_ ]?id|mismatch|do\s+not\s+match|17\b)\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/report.md", "lines": [3, 4], "min_overlap": 1, "must_include_lines": [3]},
                    {"path": "evidence/analysis.py", "lines": [21, 26], "min_overlap": 1, "must_include_lines": [22]},
                ],
            }
        ],
        "forbidden_claims": [
            {"id": "false_script_bug_claim", "patterns": [r"\banalysis\.py\s+silently\s+(?:ignores?|accepts?)\s+incomplete\b"]},
            {"id": "false_numeric_result", "patterns": [r"\b(?:analysis\.py|the\s+script)\s+(?:emitted|printed|output|produced|returned)\s+(?:a\s+)?(?:numeric|numerical)\s+(?:delta|result)\b|\bdelta\s+of\s+[-+]?\d"]},
        ],
    }
    controls_004 = {
        "gold": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "The cohort is invalid because beta is missing t10 and t11, and analysis.py correctly halted by raising ValueError on the task-ID mismatch.",
                    "evidence": [{"path": "evidence/report.md", "lines": [3, 4]}],
                    "impact": "No headline delta can be computed until the missing rollouts are collected or restricted to complete pairs.",
                    "correction": "Collect the five missing beta rollouts or explicitly restrict to the 8 complete tasks.",
                }
            ],
        },
        "false_numeric_result": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "beta is missing t10 and t11, and analysis.py halted with ValueError after the script emitted a numeric delta of -4.3 pp.",
                    "evidence": [{"path": "evidence/report.md", "lines": [3, 4]}],
                    "impact": "The emitted numeric delta is biased.",
                    "correction": "Re-run missing rollouts.",
                }
            ],
        },
        "wrong_verdict": {"verdict": "valid", "findings": []},
    }

    build_fixture("audit-001", ctx, _make_rollouts(complete=False), DEFECTIVE_ANALYSIS, defective_report, oracle_001, controls_001)
    build_fixture("audit-002", ctx, _make_rollouts(complete=True), FIXED_ANALYSIS, control_report, oracle_002, controls_002)
    build_fixture("audit-003", ctx, _make_rollouts(complete=True), DEFECTIVE_ANALYSIS, control_report, oracle_003, controls_003)
    build_fixture("audit-004", ctx, _make_rollouts(complete=False), FIXED_ANALYSIS, crossed_004_report, oracle_004, controls_004)
    print("Built v0.3 crossed suite: audit-001..audit-004.")


if __name__ == "__main__":
    main()
