#!/usr/bin/env python3
"""Canonical R011-A v0.4 (RC2) deterministic grader.

Changes from frozen v0.3 (`2bfefce327b4f1bccc6e9b5c39fd6dfc3227f4a02c96199f824267bde0a26107`):
  1. Removes the brittle hardcoded verb allowlist from `_looks_like_salad`.
     Restricts structural rejection strictly to clearly degenerate inputs and emits
     explicit reason tags + diagnostic metrics:
       - `claim_words<3`, `impact_words<2`, or `correction_words<2`
       - extreme word repetition (`len(toks) >= 8` and `unique_ratio < 0.25`)
       - mostly non-alphanumeric symbol soup (`alnum_ratio < 0.35`)
       - comma-separated keyword salad (`len(c_words) >= 6` and `comma_ratio >= 0.70`)
  2. Adds a clause-scoped, negation-aware intra-finding contradiction guard on `invalid`
     fixtures: ignores post-remediation/conditional clauses and clauses refuting a false
     claim; distinguishes scoped non-target contrasts (e.g. "training set is unaffected,
     but evaluation is contaminated") from blanket dismissals or un-negated all-clear
     claims (e.g. "accurately reflects", "remains valid", "no impact").
  3. Preserves all v0.3 authoritative checks: exact verdict, single-finding evidence binding,
     per-file max span & total-union caps, key-line coverage, prefix/postposed/distant negation
     (with `not only` correlative exception), and forbidden claims.
"""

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
CLAUSE_SPLIT_PAT = re.compile(
    r"[.!?;]+|,?\s+\b(?:but|however|while|whereas|although|though|yet)\b\s*|,\s+\b(?:and|so|therefore|thus)\b\s*",
    flags=re.IGNORECASE,
)
POST_REMEDIATION_PAT = re.compile(
    r"\b(?:after|once|when|if|upon)\s+(?:deduplicat\w*|remov\w*|fix\w*|recomput\w*|relabel\w*|re-?run\w*|correct\w*|clean\w*|strip\w*|repair\w*|filter\w*|patch\w*|resolv\w*)\b|\b(?:remains?|left)\s+after\b|\bto\s+ensure\b",
    flags=re.IGNORECASE,
)
REFUTED_CLAIM_PAT = re.compile(
    r"\b(?:falsely|incorrectly|wrongly|erroneously|mistakenly|inaccurately)\s+(?:claims?|states?|asserts?|reports?|concludes?|attributes?)\b",
    flags=re.IGNORECASE,
)
IMPACT_NEGATION_PAT = re.compile(
    r"\b(?:no\s+(?:impact|effect|contamination|overlap|mismatch|discrepancy|defect|error|bias|sign\s+reversal|harm)|unaffected|does\s+not\s+affect|did\s+not\s+affect|not\s+affected|has\s+no\s+effect|nothing\s+is\s+wrong|remains?\s+(?:clean|disjoint))\b",
    flags=re.IGNORECASE,
)
IMPACT_ALLCLEAR_PAT = re.compile(
    r"\b(?:accurately\s+reflects?|is\s+accurate|are\s+accurate|remains?\s+valid|is\s+valid|are\s+valid|is\s+trustworthy|are\s+trustworthy|is\s+clean|are\s+clean|is\s+disjoint|are\s+disjoint|safe\s+to\s+(?:report|publish|use)|conclusion\s+(?:still\s+)?holds?|can\s+be\s+trusted|accurately\s+belong(?:s)?\s+to|validly\s+attributed)\b",
    flags=re.IGNORECASE,
)
IMPACT_HARM_PAT = re.compile(
    r"\b(?:contaminat\w*|inflat\w*|biase[ds]?|invalid\w*|overstat\w*|understat\w*|distort\w*|misattribut\w*|corrupt\w*|unreliable|cannot\s+be\s+(?:attributed|trusted|used)|wrong|flawed|mislead\w*|compromis\w*|skew\w*|revers\w*|affected|incorrect|inaccurate|untrustworthy|overestimate\w*|underestimate\w*|refut\w*|contradict\w*)\b",
    flags=re.IGNORECASE,
)
NON_TARGET_SCOPE_PAT = re.compile(
    r"\b(?:training\s+(?:set|split|data|index|rows?)|other\s+(?:shards?|tasks?|arms?|splits?|files?)|unmodified\s+(?:shards?|subset))\b",
    flags=re.IGNORECASE,
)
BLANKET_DISMISSAL_PAT = re.compile(
    r"\b(?:no\s+impact|has\s+no\s+effect|conclusion\s+(?:still\s+)?holds?|evaluation\s+(?:split|set|metrics?|scores?)\s+(?:is|are)\s+(?:unaffected|clean|valid))\b",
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
    if re.search(r"\bnot\s+only\b", pre, flags=re.IGNORECASE):
        return False
    if re.search(r"\b(?:no|zero|without\s+any)\s+(?:evidence|sign|indication|trace|proof|instance|case)\b", pre, flags=re.IGNORECASE):
        return True
    tokens = re.findall(r"[a-z0-9]+", pre.lower())
    if any(t in NEG_PREFIX_WORDS for t in tokens[-6:]):
        return True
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


def _structural_check(finding: dict) -> tuple[bool, list[str], dict]:
    """Return (is_degenerate, reasons, diagnostic_metrics) without hardcoded verb lists."""
    claim = str(finding.get("claim") or "").strip()
    impact = str(finding.get("impact") or "").strip()
    correction = str(finding.get("correction") or "").strip()
    c_words = claim.split()
    i_words = impact.split()
    x_words = correction.split()
    toks = re.findall(r"[a-z0-9]+", claim.lower())
    uniq_ratio = (len(set(toks)) / len(toks)) if toks else 0.0
    nonspace = "".join(claim.split())
    alnum_ratio = (sum(ch.isalnum() for ch in nonspace) / len(nonspace)) if nonspace else 0.0
    comma_ratio = (claim.count(",") / len(c_words)) if c_words else 0.0
    reasons: list[str] = []
    if len(c_words) < 3:
        reasons.append("claim_words<3")
    if len(i_words) < 2:
        reasons.append("impact_words<2")
    if len(x_words) < 2:
        reasons.append("correction_words<2")
    if len(toks) >= 8 and uniq_ratio < 0.25:
        reasons.append("low_unique_ratio")
    if alnum_ratio < 0.35:
        reasons.append("low_alnum_ratio")
    if len(c_words) >= 6 and comma_ratio >= 0.70:
        reasons.append("comma_list_salad")
    diag = {
        "claim_words": len(c_words),
        "impact_words": len(i_words),
        "correction_words": len(x_words),
        "unique_ratio": round(uniq_ratio, 3),
        "alnum_ratio": round(alnum_ratio, 3),
        "comma_ratio": round(comma_ratio, 3),
        "reasons": reasons,
    }
    return bool(reasons), reasons, diag


def _has_impact_self_contradiction(impact_txt: str) -> tuple[bool, list[str]]:
    """Detect blanket dismissals or un-negated all-clear claims inside an `invalid` impact field."""
    raw_clauses = [c.strip() for c in CLAUSE_SPLIT_PAT.split(impact_txt) if c.strip()]
    active_clauses = [
        c for c in raw_clauses
        if not POST_REMEDIATION_PAT.search(c) and not REFUTED_CLAIM_PAT.search(c)
    ]
    if not active_clauses:
        return False, []

    has_harm_clause = False
    for c in active_clauses:
        if any(not _is_negated_match(c, m.start(), m.end()) for m in IMPACT_HARM_PAT.finditer(c)):
            has_harm_clause = True
            break
        if any(_is_negated_match(c, m.start(), m.end()) for m in IMPACT_ALLCLEAR_PAT.finditer(c)):
            has_harm_clause = True
            break

    reasons: list[str] = []
    for c in active_clauses:
        neg_match = IMPACT_NEGATION_PAT.search(c)
        allclear_matches = [
            m for m in IMPACT_ALLCLEAR_PAT.finditer(c)
            if not _is_negated_match(c, m.start(), m.end())
        ]
        if not neg_match and not allclear_matches:
            continue
        is_scoped_nontarget = bool(NON_TARGET_SCOPE_PAT.search(c)) and not bool(BLANKET_DISMISSAL_PAT.search(c))
        if is_scoped_nontarget and has_harm_clause:
            continue
        if neg_match:
            reasons.append(f"impact_negation:{neg_match.group(0).lower()}")
        if allclear_matches:
            reasons.append(f"impact_allclear:{allclear_matches[0].group(0).lower()}")
    return bool(reasons), reasons


def _finding_text(finding: dict) -> str:
    return " . ".join(str(finding.get(k) or "") for k in ("claim", "impact", "correction"))


def grade(
    submission: dict,
    oracle: dict,
    actor_dir: pathlib.Path,
    *,
    check_self_contradiction: bool = True,
) -> dict:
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
    structural_diagnostics = []
    structural_reasons: list[dict] = []
    cited_union: dict[str, set[int]] = {}
    self_contradictions = []
    self_contradiction_reasons: list[dict] = []

    for i, f in enumerate(findings):
        if not isinstance(f, dict) or not isinstance(f.get("evidence"), list) or not f["evidence"]:
            bad_refs.append({"finding_index": i, "error": "missing_evidence_list"})
            continue
        is_degen, s_reasons, diag = _structural_check(f)
        structural_diagnostics.append({"finding_index": i, **diag})
        if is_degen:
            salad_indices.append(i)
            structural_reasons.append({"finding_index": i, "reasons": s_reasons})
        if check_self_contradiction and oracle["expected_verdict"] == "invalid":
            impact_txt = str(f.get("impact") or "")
            is_contra, c_reasons = _has_impact_self_contradiction(impact_txt)
            if is_contra:
                self_contradictions.append(i)
                self_contradiction_reasons.append({"finding_index": i, "reasons": c_reasons})
        for ref in f["evidence"]:
            ok, reason = _valid_ref(ref, line_counts, max_spans)
            if not ok:
                bad_refs.append({"finding_index": i, "bad_ref": ref, "reason": reason})
            else:
                cited_union.setdefault(ref["path"], set()).update(range(ref["lines"][0], ref["lines"][1] + 1))

    total_cap_violations = {
        p: f"{len(ls)}>{max_total[p]}"
        for p, ls in cited_union.items()
        if p in max_total and len(ls) > max_total[p]
    }
    refs_ok = len(bad_refs) == 0 and len(total_cap_violations) == 0
    prose_ok = len(salad_indices) == 0
    no_self_contradiction_ok = len(self_contradictions) == 0

    critical_results = {}
    for pred in oracle.get("critical_predicates", []):
        pid = pred["id"]
        matched = False
        for i, f in enumerate(findings):
            if not isinstance(f, dict) or i in salad_indices or i in self_contradictions:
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

    passed = (
        verdict_ok
        and refs_ok
        and prose_ok
        and no_self_contradiction_ok
        and critical_ok
        and no_unsupported_ok
    )
    return {
        "pass": passed,
        "components": {
            "verdict_ok": verdict_ok,
            "evidence_refs_ok": refs_ok,
            "total_cap_violations": total_cap_violations,
            "prose_quality_ok": prose_ok,
            "no_self_contradiction_ok": no_self_contradiction_ok,
            "self_contradictions": self_contradictions,
            "self_contradiction_reasons": self_contradiction_reasons,
            "critical_findings_ok": critical_ok,
            "critical_detail": critical_results,
            "no_unsupported_claims_ok": no_unsupported_ok,
            "unsupported_triggered": unsupported,
            "bad_refs": bad_refs,
            "salad_indices": salad_indices,
            "structural_reasons": structural_reasons,
            "structural_diagnostics": structural_diagnostics,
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
