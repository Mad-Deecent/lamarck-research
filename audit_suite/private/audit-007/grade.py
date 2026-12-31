#!/usr/bin/env python3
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
