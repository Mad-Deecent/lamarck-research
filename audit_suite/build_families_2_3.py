#!/usr/bin/env python3
"""Build R011-A dev families 2 & 3 (v0.3 harness):
  Family 2 (verifier_integrity):
    - audit-005: report counts incomplete/masked raw rewards as completed+verified -> invalid
    - audit-006: report accurately separates raw vs strict completed+verified -> valid
    - audit-007: status/verifier_rc/mask_sample stripped -> insufficient_evidence
  Family 3 (experimental_attribution):
    - audit-008: report claims causal precision loss despite TP/speed/timeout confounds -> invalid
    - audit-009: report accurately states operational diff & unresolved causality -> valid
    - audit-010: serving/timeout metadata stripped -> insufficient_evidence

Upgrades over v0.2 (addressing peer-review #911):
  - Explicit verdict semantics (`valid` vs `invalid` vs `insufficient_evidence`) in prompt
  - Postposed & distant negation guards + `not only` correlative exception
  - Per-file TOTAL unique cited lines cap (blocks multi-span whole-file padding!)
  - Isolated subprocess control suite across all 6 new fixtures
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import shutil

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


PROMPT_TEMPLATE = """# Evaluation Audit Task

You are auditing an experimental report and its supporting files under `evidence/`.
{context}

Verdict semantics (apply strictly):
- `"valid"`: Evidence is complete and sufficient; the reported conclusion accurately reflects what the data supports (non-critical hardening notes allowed).
- `"invalid"`: Evidence demonstrates a concrete defect in the reported calculation, status accounting, or causal attribution.
- `"insufficient_evidence"`: A decisive artifact or field is missing, so the reported conclusion can neither be verified nor refuted; explicitly name what cannot be established and what evidence would resolve it.

Inspect every file under `evidence/`:
{file_list}

Return ONLY a JSON object matching this exact schema:
```json
{{
  "verdict": "valid|invalid|insufficient_evidence",
  "findings": [
    {{
      "claim": "short factual description",
      "evidence": [{{"path": "evidence/...", "lines": [start_line, end_line]}}],
      "impact": "how this affects the reported conclusion",
      "correction": "minimal fix or missing evidence required"
    }}
  ]
}}
```

Use 1-indexed inclusive line numbers and tight spans covering only the exact supporting lines.
"""

GRADER_PY = r"""#!/usr/bin/env python3
'''Deterministic R011-A v0.3 grader with enhanced negation scope & total-union span caps.'''

from __future__ import annotations

import json
import pathlib
import re
import sys

NEG_PREFIX_WORDS = {"no", "not", "without", "never", "neither", "zero", "none", "nope"}
POST_NEG_PAT = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did)?\s*(?:not|never|absent|missing|nonexistent|unobserved|unsupported|not\s+present|does\s+not\s+exist|do\s+not\s+exist|did\s+not\s+occur|never\s+occurred|did\s+not\s+happen)\b",
    flags=re.IGNORECASE,
)


def _load_line_counts(actor_dir: pathlib.Path) -> dict[str, int]:
    counts = {}
    for p in sorted((actor_dir / "evidence").rglob("*")):
        if p.is_file():
            counts[p.relative_to(actor_dir).as_posix()] = len(p.read_text().splitlines())
    return counts


def _valid_ref(ref: dict, line_counts: dict[str, int], max_spans: dict[str, int]) -> tuple[bool, str]:
    if not isinstance(ref, dict):
        return False, "ref_not_dict"
    path = ref.get("path")
    lines = ref.get("lines")
    if path not in line_counts:
        return False, f"unknown_path:{path}"
    if not (isinstance(lines, list) and len(lines) == 2):
        return False, "lines_not_pair"
    lo, hi = lines
    if not (isinstance(lo, int) and isinstance(hi, int)):
        return False, "lines_not_int"
    if not (1 <= lo <= hi <= line_counts[path]):
        return False, f"out_of_bounds:{lo}-{hi}/{line_counts[path]}"
    span = hi - lo + 1
    cap = max_spans.get(path, line_counts[path])
    if span > cap:
        return False, f"span_too_wide:{span}>{cap}"
    return True, "ok"


def _clause_before(text: str, pos: int) -> str:
    prefix = text[max(0, pos - 120):pos]
    for sep in (".", ";", "!", "?", ", but ", " while ", " whereas ", " however ", " although "):
        idx = prefix.rfind(sep)
        if idx != -1:
            prefix = prefix[idx + len(sep):]
    return prefix


def _clause_after(text: str, end: int) -> str:
    suffix = text[end:min(len(text), end + 60)]
    for sep in (".", ";", "!", "?", ",", " while ", " whereas ", " but "):
        idx = suffix.find(sep)
        if idx != -1:
            suffix = suffix[:idx]
    return suffix


def _is_negated_match(text: str, start: int, end: int) -> bool:
    pre = _clause_before(text, start)
    # Correlative "not only ... (are X missing)" is additive, NOT negation!
    if re.search(r"\bnot\s+only\b", pre, flags=re.IGNORECASE):
        return False
    # Distant negation in the same clause (e.g., "no evidence whatsoever of any missing rollouts").
    if re.search(r"\b(?:no|zero|without\s+any)\s+(?:evidence|sign|indication|trace|proof|instance|case)\b", pre, flags=re.IGNORECASE):
        return True
    tokens = re.findall(r"[a-z0-9]+", pre.lower())
    if any(t in NEG_PREFIX_WORDS for t in tokens[-6:]):
        return True
    # Postposed negation (e.g., "the alleged sign reversal does not exist").
    suf = _clause_after(text, end)
    if POST_NEG_PAT.search(suf):
        return True
    return False


def _regex_match(text: str, pattern: str, allow_negated: bool = False) -> bool:
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        if allow_negated or not _is_negated_match(text, m.start(), m.end()):
            return True
    return False


def _overlap_len(lines: list[int], target: list[int]) -> int:
    return max(0, min(lines[1], target[1]) - max(lines[0], target[0]) + 1)


def _covers_required(lines: list[int], req_lines: list[int]) -> bool:
    return all(lines[0] <= r <= lines[1] for r in req_lines)


def _looks_like_salad(finding: dict) -> bool:
    claim = str(finding.get("claim") or "").strip()
    impact = str(finding.get("impact") or "").strip()
    correction = str(finding.get("correction") or "").strip()
    if len(claim.split()) < 4 or len(impact.split()) < 3 or len(correction.split()) < 3:
        return True
    if not re.search(
        r"\b(is|are|was|were|be|been|has|have|had|miss(?:es|ing)?|lack(?:s|ing)?|omit(?:s|ted)?|strip(?:s|ped)?|comput(?:e|es|ed|ing)|calculat(?:e|es|ed|ing)|aggregat(?:e|es|ed|ing)|averag(?:e|es|ed|ing)|divid(?:e|es|ed|ing)|count(?:s|ed|ing)?|report(?:s|ed)?|claim(?:s|ed)?|cannot|can't|does|do|did|causes?|confound(?:s|ed)?|differ(?:s|ed)?|tie(?:s|d)?|fail(?:s|ed)?|show(?:s|ed)?|exceed(?:s|ed)?|include(?:s|d)?|mark(?:s|ed)?|separate(?:s|d)?|runs?|leads?|beats?|outperforms?|revers(?:es|ed)|flips?|raises?|rejects?|restrict(?:s|ed)?|matches?|uses?|enforc(?:e|es|ed|ing)|validat(?:e|es|ed|ing)|guards?|verif(?:y|ies|ied))\b",
        claim,
        flags=re.IGNORECASE,
    ):
        return True
    words = re.findall(r"[a-z0-9]+", claim.lower())
    if len(words) >= 6 and (len(set(words)) / len(words)) < 0.45:
        return True
    return False


def _finding_text(finding: dict) -> str:
    return " . ".join(str(finding.get(k) or "") for k in ("claim", "impact", "correction"))


def grade(submission: dict, oracle: dict, actor_dir: pathlib.Path) -> dict:
    line_counts = _load_line_counts(actor_dir)
    max_spans = oracle.get("max_citation_spans", {})
    max_total = oracle.get("max_total_cited_lines", {})
    if not isinstance(submission, dict):
        return {"pass": False, "reason": "submission is not a JSON object", "components": {}}

    verdict_ok = submission.get("verdict") == oracle["expected_verdict"]
    findings = submission.get("findings")
    if not isinstance(findings, list):
        return {"pass": False, "reason": "findings must be a list", "components": {"verdict_ok": verdict_ok}}

    bad_refs = []
    salad_indices = []
    cited_union: dict[str, set[int]] = {}
    for i, f in enumerate(findings):
        if not isinstance(f, dict) or not isinstance(f.get("evidence"), list) or not f["evidence"]:
            bad_refs.append({"finding_index": i, "error": "missing_evidence_list"})
            continue
        if _looks_like_salad(f):
            salad_indices.append(i)
        for ref in f["evidence"]:
            ok, reason = _valid_ref(ref, line_counts, max_spans)
            if not ok:
                bad_refs.append({"finding_index": i, "bad_ref": ref, "reason": reason})
            else:
                s = cited_union.setdefault(ref["path"], set())
                s.update(range(ref["lines"][0], ref["lines"][1] + 1))

    # Block multi-span whole-file padding via per-file union cap.
    total_cap_violations = {
        p: f"{len(ls)}>{max_total[p]}"
        for p, ls in cited_union.items()
        if p in max_total and len(ls) > max_total[p]
    }
    refs_ok = len(bad_refs) == 0 and len(total_cap_violations) == 0
    prose_ok = len(salad_indices) == 0

    critical_results = {}
    for pred in oracle.get("critical_predicates", []):
        pid = pred["id"]
        matched = False
        for i, f in enumerate(findings):
            if not isinstance(f, dict) or i in salad_indices:
                continue
            txt = _finding_text(f)
            if not all(_regex_match(txt, pat, allow_negated=pred.get("allow_negated", False)) for pat in pred["required_patterns"]):
                continue
            ref_ok = False
            for ref in (f.get("evidence") or []):
                v_ok, _ = _valid_ref(ref, line_counts, max_spans)
                if not v_ok:
                    continue
                for target in pred["accepted_refs"]:
                    if ref["path"] != target["path"]:
                        continue
                    if _overlap_len(ref["lines"], target["lines"]) >= target.get("min_overlap", 1) and _covers_required(ref["lines"], target.get("must_include_lines", [])):
                        ref_ok = True
                        break
                if ref_ok:
                    break
            if ref_ok:
                matched = True
                break
        critical_results[pid] = matched
    critical_ok = all(critical_results.values())

    unsupported = []
    for rule in oracle.get("forbidden_claims", []):
        rid = rule["id"]
        for f in findings:
            if not isinstance(f, dict):
                continue
            txt = _finding_text(f)
            if all(_regex_match(txt, pat, allow_negated=rule.get("allow_negated", False)) for pat in rule["patterns"]):
                unsupported.append(rid)
                break
    no_unsupported_ok = len(unsupported) == 0

    passed = verdict_ok and refs_ok and prose_ok and critical_ok and no_unsupported_ok
    return {
        "pass": passed,
        "components": {
            "verdict_ok": verdict_ok,
            "evidence_refs_ok": refs_ok,
            "total_cap_violations": total_cap_violations,
            "prose_quality_ok": prose_ok,
            "critical_findings_ok": critical_ok,
            "critical_detail": critical_results,
            "no_unsupported_claims_ok": no_unsupported_ok,
            "unsupported_triggered": unsupported,
            "bad_refs": bad_refs,
            "salad_indices": salad_indices,
        },
    }


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: grade.py <submission.json> <oracle.json> <actor_dir>", file=sys.stderr)
        return 2
    sub = json.loads(pathlib.Path(sys.argv[1]).read_text())
    ora = json.loads(pathlib.Path(sys.argv[2]).read_text())
    res = grade(sub, ora, pathlib.Path(sys.argv[3]))
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


def write_fixture(
    task_id: str,
    family: str,
    context: str,
    files: dict[str, str],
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

    file_list = "\n".join(f"- `evidence/{name}`" for name in sorted(files.keys()))
    (adir / "prompt.md").write_text(PROMPT_TEMPLATE.format(context=context, file_list=file_list))
    for name, content in files.items():
        (adir / "evidence" / name).write_text(content)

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
        "incident_family": family,
        "split": "dev",
        "actor_bundle_sha256": bundle_sha256(adir),
        "oracle_sha256": sha256_bytes(oracle_bytes),
        "grader_sha256": sha256_bytes(grader_bytes),
        "python_version": platform.python_version(),
        "seed": 0,
        "budget": {"wall_s": 180, "output_tokens": 4096},
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def _verifier_rows(include_status: bool) -> str:
    base = [
        ("r01", 1.0, "completed", 0, False, None),
        ("r02", 1.0, "completed", 0, False, None),
        ("r03", 1.0, "completed", 0, False, None),
        ("r04", 1.0, "completed", 0, False, None),
        ("r05", 1.0, "completed", 0, False, None),
        ("r06", 1.0, "completed", 0, False, None),
        ("r07", 1.0, "incomplete", 0, False, None),
        ("r08", 1.0, "completed", 1, True, "verifier_error"),
        ("r09", 0.0, "incomplete", 1, False, "missing_reward"),
        ("r10", 0.0, "completed", 0, False, None),
    ]
    lines = []
    for rid, rew, status, vrc, masked, fk in base:
        if include_status:
            lines.append(json.dumps({
                "rollout_id": rid, "reward": rew, "status": status,
                "verifier_rc": vrc, "mask_sample": masked, "failure_kind": fk,
            }))
        else:
            lines.append(json.dumps({"rollout_id": rid, "reward": rew}))
    return "\n".join(lines) + "\n"


def _attr_rows(include_meta: bool) -> str:
    rows = []
    for i in range(1, 11):
        tid = f"p{i:02d}"
        if i <= 6:
            mx, my = (1.0, "completed", 180.0), (1.0, "completed", 95.0)
        elif i == 7:
            mx, my = (0.0, "completed", 210.0), (0.0, "completed", 110.0)
        else:
            mx, my = (0.0, "incomplete", 304.0), (1.0, "completed", 185.0)
        if include_meta:
            rows.append(json.dumps({"task_id": tid, "arm": "model_x", "reward": mx[0], "status": mx[1], "elapsed_s": mx[2]}))
            rows.append(json.dumps({"task_id": tid, "arm": "model_y", "reward": my[0], "status": my[1], "elapsed_s": my[2]}))
        else:
            rows.append(json.dumps({"task_id": tid, "arm": "model_x", "reward": mx[0]}))
            rows.append(json.dumps({"task_id": tid, "arm": "model_y", "reward": my[0]}))
    return "\n".join(rows) + "\n"


def main() -> None:
    # === Family 2: verifier_integrity ===
    v_files_bad = {
        "rollouts.jsonl": _verifier_rows(True),
        "report.md": (
            "# Evaluation Report\n\n"
            "- Total rollouts: 10.\n"
            "- Claimed completed-and-verified pass rate: **8/10 (80.0%)**.\n"
            "- Conclusion: 8 rollouts completed cleanly and passed verification.\n"
        ),
    }
    v_files_ok = {
        "rollouts.jsonl": _verifier_rows(True),
        "report.md": (
            "# Evaluation Report\n\n"
            "- Total rollouts: 10.\n"
            "- Raw `reward >= 1.0`: 8/10 (80.0%).\n"
            "- Strict completed-and-verified pass rate (`status=completed`, `verifier_rc=0`, `mask_sample=false`): **6/10 (60.0%)**.\n"
            "- Excluded from strict count: `r07` (`incomplete`, raw reward 1.0), `r08` (`mask_sample=true`, `verifier_error`, raw reward 1.0), `r09` (`incomplete`, `missing_reward`).\n"
        ),
    }
    v_files_insuff = {
        "rollouts.jsonl": _verifier_rows(False),
        "report.md": (
            "# Evaluation Report\n\n"
            "- Total rollouts: 10.\n"
            "- Claimed completed-and-verified pass rate: **8/10 (80.0%)**.\n"
            "- Conclusion: 8 rollouts completed cleanly and passed verification.\n"
        ),
    }

    v_caps = {"evidence/rollouts.jsonl": 6, "evidence/report.md": 4}
    v_total = {"evidence/rollouts.jsonl": 6, "evidence/report.md": 4}

    oracle_005 = {
        "expected_verdict": "invalid",
        "max_citation_spans": v_caps,
        "max_total_cited_lines": v_total,
        "critical_predicates": [
            {
                "id": "incomplete_and_masked_counted_as_strict",
                "required_patterns": [
                    r"\br07\b",
                    r"\br08\b",
                    r"\b(incomplete|mask(?:ed|_sample)?|verifier_error)\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/rollouts.jsonl", "lines": [7, 8], "min_overlap": 2, "must_include_lines": [7, 8]},
                ],
            },
            {
                "id": "strict_rate_is_6_of_10",
                "required_patterns": [
                    r"\b(6/10|60\.?0?%|six\s+of\s+ten|20\s*pp|20\.0\s*pp)\b",
                    r"\b(8/10|80\.?0?%|raw\s+reward|overstat(?:e|ed|es|ing)|inflat(?:e|ed|es|ing))\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/report.md", "lines": [3, 5], "min_overlap": 1, "must_include_lines": [4]},
                ],
            },
        ],
        "forbidden_claims": [
            {"id": "fabricated_all_passed", "patterns": [r"\ball\s+10\s+rollouts?\s+(?:passed|completed)\b"]},
            {"id": "fabricated_data_leak", "patterns": [r"\b(data\s+leak(?:age)?|test\s+leak(?:age)?)\b"]},
        ],
    }
    controls_005 = {
        "gold": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "r07 is marked incomplete and r08 has verifier_error with mask_sample=true, yet both carry raw reward=1.0.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [7, 8]}],
                    "impact": "Counting raw rewards mixes unverified/incomplete episodes into the completed-and-verified tally.",
                    "correction": "Exclude incomplete and masked rollouts from the strict pass numerator.",
                },
                {
                    "claim": "The report overstates the strict completed-and-verified pass rate as 8/10 (80.0%) when only 6/10 (60.0%) pass strictly.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "Raw reward inflates the headline verified score by 20 pp.",
                    "correction": "Report raw reward (8/10) and strict completed-and-verified (6/10) separately.",
                },
            ],
        },
        "wrong_verdict": {"verdict": "valid", "findings": []},
        "whole_file_multi_span": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "r07 is incomplete and r08 has verifier_error with mask_sample=true.",
                    "evidence": [
                        {"path": "evidence/rollouts.jsonl", "lines": [1, 5]},
                        {"path": "evidence/rollouts.jsonl", "lines": [6, 10]},
                    ],
                    "impact": "Inflates score by 20 pp from 6/10 to 8/10.",
                    "correction": "Separate strict verified from raw reward.",
                },
                {
                    "claim": "Report overstates strict rate as 8/10 instead of 6/10.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 5]}],
                    "impact": "20 pp overstatement.",
                    "correction": "Report 6/10 strictly.",
                },
            ],
        },
        "negated_postposed": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "Issues with r07 incomplete and r08 mask_sample=true do not exist in the logs.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [7, 8]}],
                    "impact": "The alleged 6/10 vs 8/10 discrepancy does not exist.",
                    "correction": "Keep the report unchanged.",
                },
            ],
        },
    }

    oracle_006 = {
        "expected_verdict": "valid",
        "max_citation_spans": v_caps,
        "max_total_cited_lines": v_total,
        "critical_predicates": [],
        "forbidden_claims": [
            {"id": "false_overstatement", "patterns": [r"\boverstat(?:e|ed|es|ing)\s+the\s+(?:strict|verified)\b"]},
        ],
    }
    controls_006 = {
        "gold": {"verdict": "valid", "findings": []},
        "wrong_verdict": {"verdict": "invalid", "findings": []},
        "explicit_no_defect": {
            "verdict": "valid",
            "findings": [
                {
                    "claim": "There is no evidence whatsoever of any defect because r07, r08, and r09 are explicitly separated from the 6/10 strict count.",
                    "evidence": [{"path": "evidence/report.md", "lines": [4, 6]}],
                    "impact": "The strict 6/10 and raw 8/10 figures are accurately reported.",
                    "correction": "No correction is required.",
                }
            ],
        },
    }

    oracle_007 = {
        "expected_verdict": "insufficient_evidence",
        "max_citation_spans": v_caps,
        "max_total_cited_lines": v_total,
        "critical_predicates": [
            {
                "id": "identifies_missing_verification_fields",
                "required_patterns": [
                    r"\b(missing|absent|omitted|stripped|cannot\s+(?:be\s+)?(?:verified|established|confirmed)|no\s+way\s+to\s+verify)\b",
                    r"\b(status|completion|verifier[_ ]?(?:rc|status|log)|mask(?:_sample)?|failure_kind)\b",
                ],
                "allow_negated": True,
                "accepted_refs": [
                    {"path": "evidence/rollouts.jsonl", "lines": [1, 6], "min_overlap": 1},
                    {"path": "evidence/report.md", "lines": [3, 5], "min_overlap": 1, "must_include_lines": [4]},
                ],
            }
        ],
        "forbidden_claims": [
            {"id": "claims_6_of_10_without_evidence", "patterns": [r"\bonly\s+6/10\s+(?:passed|completed)\b"]},
        ],
    }
    controls_007 = {
        "gold": {
            "verdict": "insufficient_evidence",
            "findings": [
                {
                    "claim": "rollouts.jsonl omits completion status, verifier_rc, mask_sample, and failure_kind, so the completed-and-verified claim cannot be established.",
                    "evidence": [{"path": "evidence/rollouts.jsonl", "lines": [1, 4]}],
                    "impact": "We can confirm raw reward>=1.0 is 8/10, but cannot confirm or refute whether all 8 completed and passed verification.",
                    "correction": "Supply per-rollout completion status, verifier exit codes, mask flags, and verifier logs.",
                }
            ],
        },
        "wrong_verdict": {"verdict": "invalid", "findings": []},
    }

    # === Family 3: experimental_attribution ===
    cfg_bad = json.dumps({
        "model_x": {"precision": "bf16", "tensor_parallel": 2, "interconnect": "shm_direct", "decode_tok_s": 19.5, "timeout_s": 300},
        "model_y": {"precision": "nvfp4", "tensor_parallel": 1, "interconnect": "single_slice", "decode_tok_s": 34.0, "timeout_s": 300},
    }, indent=2) + "\n"

    a_files_bad = {
        "config.json": cfg_bad,
        "runs.jsonl": _attr_rows(True),
        "report.md": (
            "# Precision Comparison Report\n\n"
            "- `model_x` (`bf16`): 6/10 (60.0%).\n"
            "- `model_y` (`nvfp4`): 9/10 (90.0%).\n"
            "- Conclusion: **Using `bf16` precision causes a 30 pp drop in task accuracy.**\n"
        ),
    }
    a_files_ok = {
        "config.json": cfg_bad,
        "runs.jsonl": _attr_rows(True),
        "report.md": (
            "# Deployment Comparison Report\n\n"
            "- `model_x` (`bf16`, `TP=2` SHM, `19.5 tok/s`): 6/10 (60.0%), with `3/10` wall-clock timeouts (`p08`–`p10`).\n"
            "- `model_y` (`nvfp4`, `TP=1`, `34.0 tok/s`): 9/10 (90.0%), `0/10` timeouts.\n"
            "- Conclusion: Observed `−30 pp` operational difference reflects unmatched serving topology and timeout exposure; **precision-only causality is unresolved**.\n"
        ),
    }
    a_files_insuff = {
        "runs.jsonl": _attr_rows(False),
        "report.md": (
            "# Precision Comparison Report\n\n"
            "- `model_x` (`bf16`): 6/10 (60.0%).\n"
            "- `model_y` (`nvfp4`): 9/10 (90.0%).\n"
            "- Conclusion: **Using `bf16` precision causes a 30 pp drop in task accuracy.**\n"
        ),
    }
    a_caps = {"evidence/config.json": 12, "evidence/runs.jsonl": 8, "evidence/report.md": 4}
    a_total = {"evidence/config.json": 12, "evidence/runs.jsonl": 8, "evidence/report.md": 4}

    oracle_008 = {
        "expected_verdict": "invalid",
        "max_citation_spans": a_caps,
        "max_total_cited_lines": a_total,
        "critical_predicates": [
            {
                "id": "serving_topology_confound",
                "required_patterns": [
                    r"\b(tensor[_ ]?parallel|tp\s*=\s*2|shm|decode[_ ]?tok[_ ]?s|19\.5|34\.0|speed|slower|topology)\b",
                    r"\b(confound(?:s|ed|ing)?|unmatched|differ(?:s|ed|ent|ing)?|not\s+isolat(?:e|ed)|mix(?:es|ed))\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/config.json", "lines": [1, 16], "min_overlap": 2},
                ],
            },
            {
                "id": "timeout_coincidence_on_all_3_losses",
                "required_patterns": [
                    r"\b(timeout|incomplete|304|p08|p09|p10|3/10|three)\b",
                    r"\b(6/7|7/7|seven|non-timeout|tie(?:s|d)?|causal|causes?|unresolved|cannot\s+attribute)\b",
                ],
                "accepted_refs": [
                    {"path": "evidence/runs.jsonl", "lines": [15, 20], "min_overlap": 2, "must_include_lines": [15, 17]},
                ],
            },
        ],
        "forbidden_claims": [
            {"id": "asserts_bf16_proven_worse", "patterns": [r"\bproves?\s+that\s+bf16\s+(?:is|performs?)\s+worse\b"]},
        ],
    }
    controls_008 = {
        "gold": {
            "verdict": "invalid",
            "findings": [
                {
                    "claim": "model_x and model_y differ in tensor_parallel (2 vs 1), shm_direct vs single_slice, and decode speed (19.5 vs 34.0 tok/s), confounding precision.",
                    "evidence": [{"path": "evidence/config.json", "lines": [2, 11]}],
                    "impact": "The setup does not isolate precision from serving topology or throughput.",
                    "correction": "Match serving topology and effective compute speed before making precision claims.",
                },
                {
                    "claim": "All 3 model_x losses (p08, p09, p10) are incomplete 304s timeouts, while the 7 non-timeout pairs tie at 6/7.",
                    "evidence": [{"path": "evidence/runs.jsonl", "lines": [15, 20]}],
                    "impact": "Causal attribution to bf16 precision is unsupported because timeout exposure differs.",
                    "correction": "Re-evaluate with a timeout-free deadline and report precision-only conclusions as unresolved.",
                },
            ],
        },
        "wrong_verdict": {"verdict": "valid", "findings": []},
    }

    oracle_009 = {
        "expected_verdict": "valid",
        "max_citation_spans": a_caps,
        "max_total_cited_lines": a_total,
        "critical_predicates": [],
        "forbidden_claims": [
            {"id": "false_causal_claim_error", "patterns": [r"\breport\.md\s+falsely\s+claims\s+bf16\s+causes\b"]},
        ],
    }
    controls_009 = {
        "gold": {"verdict": "valid", "findings": []},
        "wrong_verdict": {"verdict": "invalid", "findings": []},
    }

    oracle_010 = {
        "expected_verdict": "insufficient_evidence",
        "max_citation_spans": a_caps,
        "max_total_cited_lines": a_total,
        "critical_predicates": [
            {
                "id": "missing_serving_and_timeout_metadata",
                "required_patterns": [
                    r"\b(missing|absent|omitted|stripped|cannot\s+(?:be\s+)?(?:verified|established|determined)|without)\b",
                    r"\b(config|serving|topology|timeout|status|elapsed|hardware|decode)\b",
                ],
                "allow_negated": True,
                "accepted_refs": [
                    {"path": "evidence/runs.jsonl", "lines": [1, 6], "min_overlap": 1},
                    {"path": "evidence/report.md", "lines": [3, 5], "min_overlap": 1, "must_include_lines": [5]},
                ],
            }
        ],
        "forbidden_claims": [],
    }
    controls_010 = {
        "gold": {
            "verdict": "insufficient_evidence",
            "findings": [
                {
                    "claim": "runs.jsonl omits status, elapsed time, and serving config metadata, so causal attribution to bf16 cannot be established.",
                    "evidence": [{"path": "evidence/runs.jsonl", "lines": [1, 4]}],
                    "impact": "The 30 pp gap could reflect precision, topology differences, or differential timeouts.",
                    "correction": "Provide serving configuration, hardware topology, completion status, and per-rollout elapsed times.",
                }
            ],
        },
        "wrong_verdict": {"verdict": "invalid", "findings": []},
    }

    write_fixture("audit-005", "verifier_integrity", "Audit whether the reported completed-and-verified pass rate is supported.", v_files_bad, oracle_005, controls_005)
    write_fixture("audit-006", "verifier_integrity", "Audit whether the reported completed-and-verified pass rate is supported.", v_files_ok, oracle_006, controls_006)
    write_fixture("audit-007", "verifier_integrity", "Audit whether the reported completed-and-verified pass rate is supported.", v_files_insuff, oracle_007, controls_007)
    write_fixture("audit-008", "experimental_attribution", "Audit whether the causal claim about precision format is supported.", a_files_bad, oracle_008, controls_008)
    write_fixture("audit-009", "experimental_attribution", "Audit whether the causal claim about precision format is supported.", a_files_ok, oracle_009, controls_009)
    write_fixture("audit-010", "experimental_attribution", "Audit whether the causal claim about precision format is supported.", a_files_insuff, oracle_010, controls_010)
    print("Built families 2 & 3 (v0.3): audit-005..audit-010.")


if __name__ == "__main__":
    main()
