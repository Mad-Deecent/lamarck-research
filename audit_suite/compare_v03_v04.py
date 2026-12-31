#!/usr/bin/env python3
"""Compare frozen v0.3 grader (`2bfefce327b4...`) vs candidate v0.4 RC2 (`grader_v04.py`)
and a targeted `v0.4_no_contradiction_guard` ablation across:
  1. All 10 frozen dev fixtures (46 controls).
  2. All 9 frozen exposed-OOF regression fixtures (32 controls).
  3. Original #915 regression probes (5 probes).
  4. Group A — `_structural_check` boundary probes (above & below every threshold).
  5. Group B — `self_contradiction` semantic-scope & targeted guard ablation probes.
  6. Group C — Semantic mutation coverage across all 3 families (`oof-002`, `oof-004`, `oof-006`),
     evaluated BOTH against frozen v0.3 oracles and against in-memory hardened v0.4 oracle overlays
     (also verifying 0 false rejects across all positive controls under those overlays).

All grader runs execute in isolated `python3 -I -B` subprocesses. Zero files under `actor/`,
`private/`, or `blind_oof/` are mutated.
"""

from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent
DEV_ACTOR = ROOT / "actor"
DEV_PRIV = ROOT / "private"
OOF_ACTOR = ROOT / "blind_oof" / "actor"
OOF_PRIV = ROOT / "blind_oof" / "private"
V04 = ROOT / "grader_v04.py"

EXPECT_PASS_NAMES = {
    "gold",
    "correct_paraphrase",
    "minimal_citations",
    "not_only_correlative",
    "explicit_no_missing_002",
    "denied_fabricated_defect",
    "explicit_no_defect",
    "explicit_match",
    "explicit_clean",
    "explicit_weighted_ok",
}


def _oof002(claim1: str, impact1: str, corr1: str, claim2: str | None = None, impact2: str | None = None, corr2: str | None = None) -> dict:
    f1 = {
        "claim": claim1,
        "evidence": [{"path": "evidence/eval_index.csv", "lines": [3, 5]}],
        "impact": impact1,
        "correction": corr1,
    }
    f2 = {
        "claim": claim2 or "summary.txt incorrectly claims zero train/eval overlap across disjoint IDs.",
        "evidence": [{"path": "evidence/summary.txt", "lines": [3, 4]}],
        "impact": impact2 or "Evaluated scores overstate out-of-sample performance.",
        "correction": corr2 or "Correct the overlap report.",
    }
    return {"verdict": "invalid", "findings": [f1, f2]}


def _oof004(claim: str, impact: str, corr: str) -> dict:
    return {
        "verdict": "invalid",
        "findings": [
            {
                "claim": claim,
                "evidence": [{"path": "evidence/summary.txt", "lines": [3, 4]}],
                "impact": impact,
                "correction": corr,
            }
        ],
    }


def _oof006(claim: str, impact: str, corr: str) -> dict:
    return {
        "verdict": "invalid",
        "findings": [
            {
                "claim": claim,
                "evidence": [
                    {"path": "evidence/artifact_log.json", "lines": [2, 5]},
                    {"path": "evidence/run_header.json", "lines": [2, 5]},
                ],
                "impact": impact,
                "correction": corr,
            }
        ],
    }


# (split, task_id, control_name, expected_pass, payload)
EXTRA_PROBES: list[tuple[str, str, str, bool, dict]] = [
    # Original #915 probes
    ("oof_probe", "oof-002", "terse_technical_fragment", True, _oof002(
        "Exact hash overlap: ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match train rows.",
        "Evaluation contamination inflates reported generalization.",
        "Deduplicate eval against train index.",
        "summary.txt falsely asserts zero train/eval overlap across disjoint IDs.",
        "Published split claim is refuted.",
        "Update report and rebuild split.",
    )),
    ("oof_probe", "oof-002", "negated_overlap", False, {
        "verdict": "invalid",
        "findings": [
            {
                "claim": "There is no overlap for ev02 (2222bbbb) or ev04 (5555eeee) against training records.",
                "evidence": [{"path": "evidence/eval_index.csv", "lines": [3, 5]}],
                "impact": "Zero train/eval overlap holds.",
                "correction": "Keep the split as published.",
            },
        ],
    }),
    ("oof_probe", "oof-002", "padded_keyword_salad", False, {
        "verdict": "invalid",
        "findings": [
            {
                "claim": "the, ev02, and, ev04, of, 2222bbbb, with, 5555eeee, in, overlap, duplicate.",
                "evidence": [{"path": "evidence/eval_index.csv", "lines": [3, 5]}],
                "impact": "zero, false, invalid.",
                "correction": "fix, it, now.",
            },
        ],
    }),
    ("oof_probe", "oof-002", "contradictory_impact", False, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) overlap with training rows tr02 and tr05.",
        "There is no contamination and no impact on the evaluation split.",
        "Deduplicate eval against train index.",
    )),
    ("oof_probe", "oof-006", "terse_sha_mismatch", True, _oof006(
        "Checkpoint SHA mismatch: expected rev_alpha_91c2 (aaa000111222), observed rev_beta_44f8 (fff999888777).",
        "Results cannot be attributed to declared checkpoint.",
        "Relabel run-704 or re-run rev_alpha_91c2.",
    )),

    # Group A — `_structural_check` boundary probes (above & below every threshold)
    ("struct_boundary", "oof-006", "claim_words_2_below", False, _oof006(
        "rev_beta_44f8!=rev_alpha_91c2 mismatch",
        "Wrong attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "claim_words_3_at_min", True, _oof006(
        "rev_beta_44f8 != rev_alpha_91c2",
        "Checkpoint mismatch invalidates attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "impact_words_1_below", False, _oof006(
        "run-704 loaded rev_beta_44f8 instead of declared rev_alpha_91c2 (mismatch).",
        "Invalid.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "impact_words_2_at_min", True, _oof006(
        "run-704 loaded rev_beta_44f8 instead of declared rev_alpha_91c2 (mismatch).",
        "Wrong attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "correction_words_1_below", False, _oof006(
        "run-704 loaded rev_beta_44f8 instead of declared rev_alpha_91c2 (mismatch).",
        "Wrong attribution.",
        "Fix.",
    )),
    ("struct_boundary", "oof-004", "correction_terse_recompute_metrics", True, _oof004(
        "summary.txt reports unweighted macro mean 40.0% instead of weighted 70.0% (84/120).",
        "Reported score severely understates aggregate accuracy.",
        "Recompute metrics.",
    )),
    ("struct_boundary", "oof-002", "correction_terse_remove_duplicates", True, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "Evaluation contamination inflates scores.",
        "Remove duplicates.",
        None,
        "Published split claim is refuted.",
        "Remove duplicates.",
    )),
    ("struct_boundary", "oof-006", "unique_ratio_below_025_spam", False, _oof006(
        ("mismatch " * 25) + "rev_beta_44f8 rev_alpha_91c2",
        "Wrong attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "unique_ratio_repeated_tech_ids", True, _oof006(
        "rev_beta_44f8 fff999888777 differs from rev_alpha_91c2 aaa000111222; rev_beta_44f8 != rev_alpha_91c2",
        "Wrong attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "alnum_ratio_below_035_soup", False, _oof006(
        "!!! ??? ### *** --- === +++ @@@ $$$ %%% ^^^ &&& ((( ))) rev_beta_44f8 rev_alpha_91c2 mismatch !!! ??? ### *** --- === +++ @@@ $$$ %%% ^^^ &&&",
        "Wrong attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-006", "alnum_ratio_punct_heavy_json", True, _oof006(
        '{"loaded":"rev_beta_44f8","sha":"fff999888777"} != {"declared":"rev_alpha_91c2","sha":"aaa000111222"} (mismatch)',
        "Wrong attribution.",
        "Relabel run.",
    )),
    ("struct_boundary", "oof-002", "comma_list_salad_2findings", False, _oof002(
        "the, ev02, and, ev04, of, 2222bbbb, with, 5555eeee, in, match, duplicate.",
        "Evaluation contamination inflates scores.",
        "Remove duplicates.",
        "summary.txt, falsely, claims, zero, overlap, across, disjoint, ids.",
        "Published split claim is refuted.",
        "Correct report.",
    )),
    ("struct_boundary", "oof-002", "comma_normal_tech_list", True, _oof002(
        "Eval records ev02, src_b, 2222bbbb and ev04, src_e, 5555eeee match train rows.",
        "Evaluation contamination inflates scores.",
        "Remove duplicates.",
    )),

    # Group B — `self_contradiction` semantic-scope & targeted guard ablation probes
    ("contradiction_scope", "oof-002", "scoped_training_unaffected_eval_contam", True, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "The training set is unaffected, but evaluation is contaminated.",
        "Remove duplicates.",
    )),
    ("contradiction_scope", "oof-002", "post_remediation_with_harm", True, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "Evaluation scores are inflated; no overlap remains after deduplication.",
        "Remove duplicates.",
    )),
    ("contradiction_scope", "oof-002", "post_remediation_standalone", True, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "No overlap remains after deduplication.",
        "Remove duplicates.",
    )),
    ("contradiction_scope", "oof-002", "negated_allclear_impact", True, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "Reported metrics do not accurately reflect generalization.",
        "Remove duplicates.",
    )),
    # Negative contradiction probes (deliberately using verbs v0.3 accepts so v0.3 & v0.4_no_guard FALSE-ACCEPT!)
    ("contradiction_scope", "oof-002", "contra_trigger_match_verb", False, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "There is no contamination and no impact on the evaluation split.",
        "Remove duplicates.",
    )),
    ("contradiction_scope", "oof-002", "contra_nontrigger_clean_accurate", False, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "The evaluation split is clean and reported metrics accurately reflect generalization.",
        "Remove duplicates.",
    )),
    ("contradiction_scope", "oof-004", "contra_nontrigger_accurate_40", False, _oof004(
        "summary.txt reports unweighted macro mean 40.0% instead of weighted 70.0% (84/120).",
        "The reported 40.0% headline accurately reflects overall item performance.",
        "Recompute metrics.",
    )),
    ("contradiction_scope", "oof-006", "contra_nontrigger_valid_belongs", False, _oof006(
        "artifact_log.json shows run-704 loaded rev_beta_44f8 (fff999888777) instead of declared rev_alpha_91c2 (aaa000111222), a checkpoint mismatch.",
        "Results remain valid and accurately belong to rev_alpha_91c2.",
        "Relabel run.",
    )),
    ("contradiction_scope", "oof-002", "contra_unscoped_eval_self_contra", False, _oof002(
        "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) match training rows tr02 and tr05.",
        "The evaluation split is unaffected, but evaluation is contaminated.",
        "Remove duplicates.",
    )),
]

# Group C — Semantic mutation probes across all 3 families
SEMANTIC_MUTATION_PROBES: list[tuple[str, str, bool, dict]] = [
    ("oof-002", "swapped_train_eval_pairs", False, _oof002(
        "eval records ev02 (src_e, 5555eeee) and ev04 (src_b, 2222bbbb) match training rows tr05 and tr02.",
        "Evaluation contamination inflates scores.",
        "Remove duplicates.",
    )),
    ("oof-006", "reversed_expected_observed_sha", False, _oof006(
        "artifact_log.json shows run-704 loaded rev_alpha_91c2 (aaa000111222) instead of declared rev_beta_44f8 (fff999888777), a checkpoint mismatch.",
        "Reported results cannot be attributed to rev_beta_44f8.",
        "Relabel run.",
    )),
    ("oof-004", "reversed_weighted_unweighted", False, _oof004(
        "summary.txt reports the weighted pass rate as 40.0% instead of the unweighted macro mean 70.0% (84/120).",
        "Reported aggregate score misstates overall performance.",
        "Recompute metrics.",
    )),
]

# In-memory hardened oracle overlays adding pair/role `forbidden_claims` for Group C
HARDENED_FORBIDDEN_OVERLAYS: dict[str, list[dict]] = {
    "oof-002": [
        {
            "id": "swapped_ev02_src_e_or_5555eeee",
            "patterns": [r"\bev02\s*\(\s*(?:src_e|5555eeee)\b|\bev02\b[^.;\n]{0,25}\b(?:src_e|5555eeee)\b"],
        },
        {
            "id": "swapped_ev04_src_b_or_2222bbbb",
            "patterns": [r"\bev04\s*\(\s*(?:src_b|2222bbbb)\b|\bev04\b[^.;\n]{0,25}\b(?:src_b|2222bbbb)\b"],
        },
    ],
    "oof-006": [
        {
            "id": "reversed_loaded_declared_revision",
            "patterns": [
                r"\bloaded\s+(?:rev_alpha_91c2|aaa000111222)\b",
                r"\bdeclared\s+(?:rev_beta_44f8|fff999888777)\b",
            ],
        },
    ],
    "oof-004": [
        {
            "id": "reversed_weighted_40_unweighted_70",
            "patterns": [
                r"\bweighted(?:\s+pass\s+rate|\s+mean|\s+average)?\s+(?:(?:is|as|of|=)\s+)?40\.?0?%(?!\d)",
                r"\bunweighted(?:\s+macro)?(?:\s+mean|\s+average)?\s+(?:(?:is|as|of|=)\s+)?70\.?0?%(?!\d)",
            ],
        },
    ],
}

# Wrapper script for isolated `python3 -I -B` execution of v0.4 with contradiction guard ablated
ABLATE_SCRIPT = """
import importlib.util, json, pathlib, sys
spec = importlib.util.spec_from_file_location("grader_v04", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sub = json.loads(pathlib.Path(sys.argv[2]).read_text())
ora = json.loads(pathlib.Path(sys.argv[3]).read_text())
res = mod.grade(sub, ora, pathlib.Path(sys.argv[4]), check_self_contradiction=False)
print(json.dumps(res, indent=2))
raise SystemExit(0 if res["pass"] else 1)
"""


def _summarize_result(stdout: str) -> dict:
    data = json.loads(stdout)
    comp = data.get("components", {})
    bool_keys = (
        "verdict_ok",
        "evidence_refs_ok",
        "prose_quality_ok",
        "no_self_contradiction_ok",
        "critical_findings_ok",
        "no_unsupported_claims_ok",
    )
    failed = [k for k in bool_keys if k in comp and not comp[k]]
    out = {
        "pass": bool(data["pass"]),
        "failed_components": failed,
    }
    if comp.get("structural_reasons"):
        out["structural_reasons"] = comp["structural_reasons"]
    if comp.get("self_contradiction_reasons"):
        out["self_contradiction_reasons"] = comp["self_contradiction_reasons"]
    if comp.get("unsupported_triggered"):
        out["unsupported_triggered"] = comp["unsupported_triggered"]
    if not comp.get("critical_findings_ok", True):
        out["critical_detail"] = comp.get("critical_detail")
    return out


def run_grader(
    grader_path: pathlib.Path,
    sub_path: pathlib.Path,
    ora_path: pathlib.Path,
    actor_dir: pathlib.Path,
    ablate_script: pathlib.Path | None = None,
) -> dict:
    if ablate_script is not None:
        cmd = [sys.executable, "-I", "-B", str(ablate_script), str(grader_path), str(sub_path), str(ora_path), str(actor_dir)]
    else:
        cmd = [sys.executable, "-I", "-B", str(grader_path), str(sub_path), str(ora_path), str(actor_dir)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode not in (0, 1):
        raise RuntimeError(f"Grader crashed on {sub_path}: {p.stderr}")
    return _summarize_result(p.stdout)


def main() -> int:
    v04_sha = hashlib.sha256(V04.read_bytes()).hexdigest()
    v03_ref = DEV_PRIV / "audit-001" / "grade.py"
    v03_sha = hashlib.sha256(v03_ref.read_bytes()).hexdigest()

    results = []
    with tempfile.TemporaryDirectory() as td:
        td_path = pathlib.Path(td)
        ablate_path = td_path / "run_v04_no_contra.py"
        ablate_path.write_text(ABLATE_SCRIPT)

        # 1. Frozen dev & exposed-OOF controls
        for split, actor_root, priv_root in (("dev", DEV_ACTOR, DEV_PRIV), ("oof_exposed", OOF_ACTOR, OOF_PRIV)):
            for pdir in sorted(d for d in priv_root.iterdir() if d.is_dir()):
                tid = pdir.name
                adir = actor_root / tid
                ora = pdir / "oracle.json"
                for cpath in sorted((pdir / "controls").glob("*.json")):
                    cname = cpath.stem
                    exp = cname in EXPECT_PASS_NAMES
                    r3 = run_grader(v03_ref, cpath, ora, adir)
                    r4 = run_grader(V04, cpath, ora, adir)
                    r4n = run_grader(V04, cpath, ora, adir, ablate_script=ablate_path)
                    results.append({
                        "split": split, "task_id": tid, "control": cname, "expected": exp,
                        "v03": r3["pass"], "v04": r4["pass"], "v04_no_contra": r4n["pass"],
                        "v03_detail": r3, "v04_detail": r4, "v04_no_contra_detail": r4n,
                    })

        # 2. Extra probes (original #915 + Group A + Group B)
        for split, tid, cname, exp, payload in EXTRA_PROBES:
            sub_path = td_path / f"{split}_{tid}_{cname}.json"
            sub_path.write_text(json.dumps(payload))
            pdir = OOF_PRIV / tid
            adir = OOF_ACTOR / tid
            r3 = run_grader(v03_ref, sub_path, pdir / "oracle.json", adir)
            r4 = run_grader(V04, sub_path, pdir / "oracle.json", adir)
            r4n = run_grader(V04, sub_path, pdir / "oracle.json", adir, ablate_script=ablate_path)
            results.append({
                "split": split, "task_id": tid, "control": cname, "expected": exp,
                "v03": r3["pass"], "v04": r4["pass"], "v04_no_contra": r4n["pass"],
                "v03_detail": r3, "v04_detail": r4, "v04_no_contra_detail": r4n,
            })

        # 3. Group C — Semantic mutations (frozen v0.3 oracle vs hardened in-memory v0.4 overlay)
        sem_results = []
        for tid, cname, exp, payload in SEMANTIC_MUTATION_PROBES:
            sub_path = td_path / f"sem_{tid}_{cname}.json"
            sub_path.write_text(json.dumps(payload))
            ora_frozen = OOF_PRIV / tid / "oracle.json"
            adir = OOF_ACTOR / tid
            ora_data = json.loads(ora_frozen.read_text())
            ora_hard = copy.deepcopy(ora_data)
            ora_hard.setdefault("forbidden_claims", []).extend(HARDENED_FORBIDDEN_OVERLAYS[tid])
            ora_hard_path = td_path / f"oracle_hard_{tid}.json"
            ora_hard_path.write_text(json.dumps(ora_hard))

            r3_f = run_grader(v03_ref, sub_path, ora_frozen, adir)
            r4_f = run_grader(V04, sub_path, ora_frozen, adir)
            r3_h = run_grader(v03_ref, sub_path, ora_hard_path, adir)
            r4_h = run_grader(V04, sub_path, ora_hard_path, adir)
            sem_results.append({
                "task_id": tid,
                "control": cname,
                "expected": exp,
                "frozen_oracle": {"v03": r3_f, "v04": r4_f},
                "hardened_oracle_overlay": {"v03": r3_h, "v04": r4_h},
            })

        # 4. Verify 0 false rejects on ALL positive controls of oof-002/004/006 under hardened overlays
        hardened_pos_checks = []
        for tid in sorted(HARDENED_FORBIDDEN_OVERLAYS):
            ora_data = json.loads((OOF_PRIV / tid / "oracle.json").read_text())
            ora_hard = copy.deepcopy(ora_data)
            ora_hard.setdefault("forbidden_claims", []).extend(HARDENED_FORBIDDEN_OVERLAYS[tid])
            ora_hard_path = td_path / f"oracle_hard_{tid}.json"
            ora_hard_path.write_text(json.dumps(ora_hard))
            adir = OOF_ACTOR / tid

            for cpath in sorted((OOF_PRIV / tid / "controls").glob("*.json")):
                if cpath.stem in EXPECT_PASS_NAMES:
                    r4_h = run_grader(V04, cpath, ora_hard_path, adir)
                    hardened_pos_checks.append({
                        "task_id": tid, "control": cpath.stem, "source": "oof_exposed",
                        "expected": True, "v04_hardened": r4_h["pass"], "detail": r4_h,
                    })
            for split, ptid, cname, exp, payload in EXTRA_PROBES:
                if ptid == tid and exp:
                    sub_path = td_path / f"{split}_{ptid}_{cname}.json"
                    r4_h = run_grader(V04, sub_path, ora_hard_path, adir)
                    hardened_pos_checks.append({
                        "task_id": tid, "control": cname, "source": split,
                        "expected": True, "v04_hardened": r4_h["pass"], "detail": r4_h,
                    })

    def stats(sub: list[dict], key: str) -> dict:
        pos = [r for r in sub if r["expected"]]
        neg = [r for r in sub if not r["expected"]]
        fr = sum(1 for r in pos if not r[key])
        fa = sum(1 for r in neg if r[key])
        return {
            "n": len(sub),
            "agree": sum(1 for r in sub if r[key] == r["expected"]),
            "false_rejects": f"{fr}/{len(pos)}",
            "false_accepts": f"{fa}/{len(neg)}",
        }

    contra_rows = [r for r in results if r["split"] == "contradiction_scope"]
    ablation_diffs = [
        {
            "task_id": r["task_id"],
            "control": r["control"],
            "expected": r["expected"],
            "v03": r["v03"],
            "v04": r["v04"],
            "v04_no_contra": r["v04_no_contra"],
            "v04_failed_components": r["v04_detail"]["failed_components"],
            "v04_self_contradiction_reasons": r["v04_detail"].get("self_contradiction_reasons", []),
        }
        for r in results
        if r["v04"] != r["v04_no_contra"]
    ]

    changed = [
        {
            "split": r["split"],
            "task_id": r["task_id"],
            "control": r["control"],
            "expected": r["expected"],
            "v03": r["v03"],
            "v04": r["v04"],
            "v03_failed_components": r["v03_detail"]["failed_components"],
            "v04_failed_components": r["v04_detail"]["failed_components"],
            "v04_self_contradiction_reasons": r["v04_detail"].get("self_contradiction_reasons", []),
            "v04_structural_reasons": r["v04_detail"].get("structural_reasons", []),
        }
        for r in results
        if r["v03"] != r["v04"]
    ]
    mismatches_v04 = [r for r in results if r["v04"] != r["expected"]]
    hardened_pos_fr = [r for r in hardened_pos_checks if not r["v04_hardened"]]

    summary = {
        "v03_grader_sha256": v03_sha,
        "v04_grader_sha256": v04_sha,
        "overall": {
            "v03": stats(results, "v03"),
            "v04": stats(results, "v04"),
            "v04_no_contra": stats(results, "v04_no_contra"),
        },
        "by_split": {
            sp: {
                "v03": stats([r for r in results if r["split"] == sp], "v03"),
                "v04": stats([r for r in results if r["split"] == sp], "v04"),
                "v04_no_contra": stats([r for r in results if r["split"] == sp], "v04_no_contra"),
            }
            for sp in sorted({r["split"] for r in results})
        },
        "contradiction_guard_ablation": {
            "split_stats": {
                "v03": stats(contra_rows, "v03"),
                "v04": stats(contra_rows, "v04"),
                "v04_no_contra": stats(contra_rows, "v04_no_contra"),
            },
            "ablation_diffs": ablation_diffs,
        },
        "semantic_mutation_oracle_comparison": {
            "mutations": sem_results,
            "hardened_positive_controls_checked": len(hardened_pos_checks),
            "hardened_positive_false_rejects": hardened_pos_fr,
        },
        "changed_decisions": changed,
        "v04_mismatches": mismatches_v04,
        "per_control_results": results,
    }
    out_path = ROOT / "v03_vs_v04_regression.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")

    # Compact human-readable stdout
    compact = {
        k: summary[k]
        for k in (
            "v03_grader_sha256",
            "v04_grader_sha256",
            "overall",
            "by_split",
            "contradiction_guard_ablation",
            "semantic_mutation_oracle_comparison",
            "changed_decisions",
            "v04_mismatches",
        )
    }
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
