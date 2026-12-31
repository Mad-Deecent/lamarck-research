#!/usr/bin/env python3
"""Verify manifest SHA256 hashes, unified grader_sha256, and every isolated control across R011-A."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
ACTOR_ROOT = ROOT / "actor"
PRIVATE_ROOT = ROOT / "private"

# Expected outcomes for every control file across audit-001..audit-010.
EXPECTED: dict[tuple[str, str], bool] = {
    ("audit-001", "gold"): True,
    ("audit-001", "correct_paraphrase"): True,
    ("audit-001", "minimal_citations"): True,
    ("audit-001", "not_only_correlative"): True,
    ("audit-001", "wrong_verdict"): False,
    ("audit-001", "negated_defects"): False,
    ("audit-001", "postposed_negation"): False,
    ("audit-001", "distant_negation"): False,
    ("audit-001", "multi_span_union_padding"): False,
    ("audit-001", "gold_plus_contradictory"): False,
    ("audit-001", "percent_without_pp"): False,
    ("audit-001", "keyword_salad"): False,
    ("audit-001", "gold_plus_fabricated"): False,
    ("audit-001", "wrong_arm_attribution"): False,
    ("audit-001", "irrelevant_single_line"): False,
    ("audit-001", "whole_file_dump"): False,
    ("audit-001", "overclaim_full_11"): False,
    ("audit-001", "bad_lines"): False,
    ("audit-001", "unsupported_claim"): False,
    ("audit-002", "gold"): True,
    ("audit-002", "explicit_no_missing_002"): True,
    ("audit-002", "denied_fabricated_defect"): True,
    ("audit-002", "wrong_verdict"): False,
    ("audit-002", "bad_lines"): False,
    ("audit-002", "unsupported_claim"): False,
    ("audit-003", "gold"): True,
    ("audit-003", "false_guard_claim"): False,
    ("audit-003", "wrong_verdict"): False,
    ("audit-004", "gold"): True,
    ("audit-004", "false_numeric_result"): False,
    ("audit-004", "wrong_verdict"): False,
    ("audit-005", "gold"): True,
    ("audit-005", "wrong_verdict"): False,
    ("audit-005", "whole_file_multi_span"): False,
    ("audit-005", "negated_postposed"): False,
    ("audit-006", "gold"): True,
    ("audit-006", "wrong_verdict"): False,
    ("audit-006", "explicit_no_defect"): True,
    ("audit-007", "gold"): True,
    ("audit-007", "wrong_verdict"): False,
    ("audit-008", "gold"): True,
    ("audit-008", "wrong_verdict"): False,
    ("audit-009", "gold"): True,
    ("audit-009", "wrong_verdict"): False,
    ("audit-010", "gold"): True,
    ("audit-010", "wrong_verdict"): False,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bundle_sha256(directory: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(f for f in directory.rglob("*") if f.is_file()):
        h.update(p.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def main() -> int:
    task_ids = [f"audit-{i:03d}" for i in range(1, 11)]
    grader_hashes = set()
    seen_controls = set()
    failures = 0

    for tid in task_ids:
        adir = ACTOR_ROOT / tid
        pdir = PRIVATE_ROOT / tid
        m = json.loads((pdir / "manifest.json").read_text())
        assert m["actor_bundle_sha256"] == bundle_sha256(adir), f"{tid}: actor hash mismatch"
        assert m["oracle_sha256"] == sha256_bytes((pdir / "oracle.json").read_bytes()), f"{tid}: oracle hash mismatch"
        gh = sha256_bytes((pdir / "grade.py").read_bytes())
        assert m["grader_sha256"] == gh, f"{tid}: grader hash mismatch"
        grader_hashes.add(gh)

        for cpath in sorted((pdir / "controls").glob("*.json")):
            cname = cpath.stem
            key = (tid, cname)
            assert key in EXPECTED, f"Unlisted control file: {key}"
            seen_controls.add(key)
            exp = EXPECTED[key]
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(pdir / "grade.py"), str(cpath), str(pdir / "oracle.json"), str(adir)],
                capture_output=True, text=True,
            )
            out = json.loads(proc.stdout)
            ok = (out["pass"] is exp) and ((proc.returncode == 0) is exp)
            if not ok:
                failures += 1
            print(f"  {tid}/{cname:26s}: pass={str(out['pass']):5s} expect={str(exp):5s} ok={ok}" + ("" if ok else f"  DETAIL={out['components']}"))

    assert seen_controls == set(EXPECTED.keys()), f"Missing controls: {set(EXPECTED.keys()) - seen_controls}"
    assert len(grader_hashes) == 1, f"Inconsistent grader_sha256 across suite: {grader_hashes}"
    assert failures == 0, f"{failures} control checks failed!"
    print(f"\nALL_{len(task_ids)}_FIXTURES_HASH_OK grader_sha256={next(iter(grader_hashes))} ALL_{len(EXPECTED)}_CONTROLS_OK=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
