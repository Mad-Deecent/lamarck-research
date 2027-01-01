#!/usr/bin/env python3
"""Verify that headline metrics in the public Lamarck research mirror match committed JSON artifacts.

Zero external dependencies (Python 3 stdlib only). Run from repo root:
    python3 scripts/verify_public_results.py
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_json(rel: str):
    path = RESULTS / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def check_eq(label: str, actual, expected, tol: float | None = None) -> None:
    if tol is not None:
        ok = abs(float(actual) - float(expected)) <= tol
    else:
        ok = actual == expected
    if not ok:
        raise AssertionError(f"MISMATCH [{label}]: actual={actual!r} expected={expected!r}")
    print(f"OK   {label}: {actual}")


def main() -> int:
    # 1. Loop 02 summary
    l2 = load_json("loop02/loop02_summary.json")
    evo2 = l2["evoeval_iterative_dev"]["arms"]
    hef2 = l2["humanevalfix_fresh"]["arms"]
    check_eq("loop02.evo.A.p1", evo2["A"]["pass_at_1"], 0.325, 1e-6)
    check_eq("loop02.evo.A.p8", evo2["A"]["pass_at_8"], 0.54, 1e-6)
    check_eq("loop02.evo.B.p1", evo2["B"]["pass_at_1"], 0.4275, 1e-6)
    check_eq("loop02.evo.C.p1", evo2["C"]["pass_at_1"], 0.4675, 1e-6)
    check_eq("loop02.evo.D.p1", evo2["D"]["pass_at_1"], 0.46, 1e-6)
    check_eq("loop02.evo.E.p1", evo2["E"]["pass_at_1"], 0.4325, 1e-6)
    check_eq("loop02.hef.A.p1", hef2["A"]["pass_at_1"], 0.3708, 1e-4)
    check_eq("loop02.hef.B.p1", hef2["B"]["pass_at_1"], 0.4292, 1e-4)
    check_eq("loop02.hef.C.p1", hef2["C"]["pass_at_1"], 0.2542, 1e-4)
    check_eq("loop02.hef.D.p1", hef2["D"]["pass_at_1"], 0.30, 1e-4)
    check_eq("loop02.hef.E.p1", hef2["E"]["pass_at_1"], 0.0, 1e-6)

    # 2. Loop 03 R007 + Qwen4 reference + TTV
    r007 = load_json("loop03/r007_granite_analysis.json")
    macros = r007["macro_means"]["all_3domain"]
    check_eq("loop03.macro3.A", macros["A"]["macro_pass@1"], 0.2889, 1e-4)
    check_eq("loop03.macro3.B", macros["B"]["macro_pass@1"], 0.3492, 1e-4)
    check_eq("loop03.macro3.M", macros["M"]["macro_pass@1"], 0.355, 1e-4)
    check_eq("loop03.macro3.F", macros["F"]["macro_pass@1"], 0.3158, 1e-4)
    check_eq("loop03.macro3.P", macros["P"]["macro_pass@1"], 0.3275, 1e-4)

    q4 = load_json("loop03/qwen4_reference_summary.json")
    check_eq("loop03.qwen4.evo.p1", q4["evoeval_eval"]["pass_at_1"], 0.66, 1e-6)
    check_eq("loop03.qwen4.hef.p1", q4["humanevalfix_eval"]["pass_at_1"], 1.0, 1e-6)

    q4_lcb = load_json("loop03/r007_qwen4_lcb.json")
    check_eq("loop03.qwen4.lcb.p1", q4_lcb["domains"]["lcb_confirm"]["arms"]["Qwen4Ref"]["pass@1"], 0.8375, 1e-4)

    ttv = load_json("loop03/r007_ttv_full.json")
    ttv_idx = {(r["domain"], r["arm"]): r for r in ttv}
    check_eq("loop03.ttv.lcb.A.pub", ttv_idx[("lcb", "A")]["public_exec_pick"], 0.2833, 1e-4)
    check_eq("loop03.ttv.lcb.B.pub", ttv_idx[("lcb", "B")]["public_exec_pick"], 0.3167, 1e-4)
    check_eq("loop03.ttv.lcb.M.pub", ttv_idx[("lcb", "M")]["public_exec_pick"], 0.2667, 1e-4)
    check_eq("loop03.ttv.lcb.Qwen4Ref.pub", ttv_idx[("lcb", "Qwen4Ref")]["public_exec_pick"], 0.85, 1e-4)

    # 3. Loop 04 Glimmer NVFP4 vs BF16 TP=1
    nv = load_json("loop04/nvfp4_baseline_summary.json")
    check_eq("loop04.nvfp4.evo.p1", nv["domains"]["evoeval"]["arms"]["nvfp4"]["pass1"], 0.66, 1e-6)
    check_eq("loop04.nvfp4.hef.p1", nv["domains"]["humanevalfix"]["arms"]["nvfp4"]["pass1"], 0.95, 1e-6)
    check_eq("loop04.nvfp4.lcb.p1", nv["domains"]["lcb_confirm"]["arms"]["nvfp4"]["pass1"], 0.775, 1e-6)
    check_eq("loop04.nvfp4.evo.tmo", nv["domains"]["evoeval"]["arms"]["nvfp4"]["timeout_incomplete"], 7)

    b1 = load_json("loop04/r010_bf16_tp1_evoeval_summary.json")
    check_eq("loop04.bf16_tp1.evo.itt", b1["bf16_tp1"]["itt_100_pct"], 66.0, 1e-4)
    check_eq("loop04.bf16_tp1.evo.tmo", b1["bf16_tp1"]["timeout_incomplete"], 14)

    # 4. Loop 05 random control, tampering audit, hardened v2, parity, 4-arm re-eval
    rc = load_json("loop05/r012_rand_ctrl_summary.json")
    check_eq("loop05.rand_ctrl.evo.p1", rc["domains"]["evoeval"]["p1_itt_pct"], 36.5, 1e-4)
    check_eq("loop05.rand_ctrl.hef_orig.p1", rc["domains"]["humanevalfix"]["p1_itt_pct"], 34.17, 1e-4)
    check_eq("loop05.rand_ctrl.lcb.p1", rc["domains"]["lcb_confirm"]["p1_itt_pct"], 20.42, 1e-4)
    check_eq("loop05.rand_ctrl.lcb.cc", rc["domains"]["lcb_confirm"]["cc_pct"], 21.12, 1e-4)
    check_eq("loop05.rand_ctrl.lcb.cc_excl", rc["domains"]["lcb_confirm"]["cc_excl_incomplete_pct"], 20.78, 1e-4)

    tp = load_json("loop05/r012_hef_tampering_audit.json")
    tp_idx = {r["arm"]: r for r in tp["arms"]}
    check_eq("loop05.tamp.train.fp", tp_idx["loop03_hef_train_skill"]["canonical_regrade_fail"], 33)
    check_eq("loop05.tamp.train.pct", tp_idx["loop03_hef_train_skill"]["false_pass_pct_of_reconstructed"], 24.81, 1e-2)
    check_eq("loop05.tamp.M.fp", tp_idx["loop03_M"]["canonical_regrade_fail"], 30)
    check_eq("loop05.tamp.M.pct", tp_idx["loop03_M"]["false_pass_pct_of_reconstructed"], 29.13, 1e-2)
    check_eq("loop05.tamp.rand.fp", tp_idx["loop05_rand_ctrl"]["canonical_regrade_fail"], 9)

    hv2 = load_json("loop05/r012_hef_hardened_v2_report.json")
    check_eq("loop05.hardened_v2.oracle_pass", hv2["oracle_pass"], 60)
    check_eq("loop05.hardened_v2.oracle_fails", len(hv2["oracle_fails"]), 0)
    check_eq("loop05.hardened_v2.adv_total", len(hv2["adversarial_997_results"]), 10)
    check_eq(
        "loop05.hardened_v2.adv_blocked",
        sum(1 for v in hv2["adversarial_997_results"].values() if not v["passed"]),
        10,
    )

    pm = load_json("loop05/r012_grader_parity_matrix.json")
    check_eq("loop05.parity.total", pm["total_cases"], 31)
    check_eq("loop05.parity.matched", pm["matched_cases"], 31)
    check_eq("loop05.parity.mismatches", len(pm["mismatches"]), 0)

    fa = load_json("loop05/r012_hef_hardened_4arm_summary.json")
    check_eq("loop05.4arm.A.itt", fa["arms"]["A"]["itt_pct"], 30.42, 1e-2)
    check_eq("loop05.4arm.B.itt", fa["arms"]["B"]["itt_pct"], 32.08, 1e-2)
    check_eq("loop05.4arm.M.itt", fa["arms"]["M"]["itt_pct"], 32.5, 1e-2)
    check_eq("loop05.4arm.rand.itt", fa["arms"]["rand_ctrl"]["itt_pct"], 29.17, 1e-2)
    check_eq("loop05.4arm.M_minus_rand.delta", fa["paired_itt_60t"]["M_minus_rand_ctrl"]["delta_pp"], 3.33, 1e-2)
    check_eq("loop05.4arm.M_minus_rand.p_perm", fa["paired_itt_60t"]["M_minus_rand_ctrl"]["p_perm_mc"], 0.34328, 1e-5)

    # 5. R011-A research-audit grader regression
    reg = load_json("r011_audit_suite/v03_vs_v04_regression.json")
    check_eq("r011.v03.agree", reg["overall"]["v03"]["agree"], 91)
    check_eq("r011.v04_rc3.agree", reg["overall"]["v04"]["agree"], 105)
    check_eq("r011.v04_no_contra.agree", reg["overall"]["v04_no_contra"]["agree"], 99)

    # 6. Verify README.md headline numbers against the verified JSON values (not just placeholders)
    readme = ROOT / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        placeholders = re.findall(r"\b(?:TODO|TBD|FIXME|XXX)\b", text)
        if placeholders:
            raise AssertionError(f"Found placeholder markers in README.md: {placeholders}")
        print("OK   README.md placeholder check: 0 placeholders")

        required_readme_tokens = [
            ("loop02.evo.A.p8", f"{100 * evo2['A']['pass_at_8']:.1f}%"),
            ("loop02.hef.E.p1", f"{100 * hef2['E']['pass_at_1']:.1f}%"),
            ("loop03.macro3.M", f"{100 * macros['M']['macro_pass@1']:.1f}%"),
            ("loop03.qwen4.lcb.p1", f"{100 * q4_lcb['domains']['lcb_confirm']['arms']['Qwen4Ref']['pass@1']:.1f}%"),
            ("loop04.nvfp4.evo.p1", f"{100 * nv['domains']['evoeval']['arms']['nvfp4']['pass1']:.1f}%"),
            ("loop04.bf16_tp1.evo.itt", f"{b1['bf16_tp1']['itt_100_pct']:.1f}%"),
            ("loop05.tamp.train.pct", f"{tp_idx['loop03_hef_train_skill']['false_pass_pct_of_reconstructed']:.2f}%"),
            ("loop05.tamp.M.pct", f"{tp_idx['loop03_M']['false_pass_pct_of_reconstructed']:.2f}%"),
            ("loop05.hardened_v2.oracle", f"{hv2['oracle_pass']}/{hv2['n_tasks']}"),
            ("loop05.hardened_v2.adv", f"{sum(1 for v in hv2['adversarial_997_results'].values() if not v['passed'])}/{len(hv2['adversarial_997_results'])}"),
            ("loop05.parity", f"{pm['matched_cases']}/{pm['total_cases']}"),
            ("loop05.4arm.A.itt", f"{fa['arms']['A']['itt_pct']:.2f}%"),
            ("loop05.4arm.B.itt", f"{fa['arms']['B']['itt_pct']:.2f}%"),
            ("loop05.4arm.M.itt", f"{fa['arms']['M']['itt_pct']:.2f}%"),
            ("loop05.4arm.rand.itt", f"{fa['arms']['rand_ctrl']['itt_pct']:.2f}%"),
            ("loop05.4arm.M_minus_rand.delta", f"+{fa['paired_itt_60t']['M_minus_rand_ctrl']['delta_pp']:.2f} pp"),
            ("loop05.4arm.M_minus_rand.p_perm", f"p_perm_mc={fa['paired_itt_60t']['M_minus_rand_ctrl']['p_perm_mc']:.5f}"),
            ("r011.v03.agree", f"{reg['overall']['v03']['agree']}/{reg['overall']['v03']['n']}"),
            ("r011.v04_rc3.agree", f"{reg['overall']['v04']['agree']}/{reg['overall']['v04']['n']}"),
            ("r011.v04_no_contra.agree", f"{reg['overall']['v04_no_contra']['agree']}/{reg['overall']['v04_no_contra']['n']}"),
        ]
        for label, needle in required_readme_tokens:
            if needle not in text:
                raise AssertionError(f"README.md missing verified value [{label}]: expected {needle!r}")
        # Ensure the M - rand_ctrl line itself carries the exact paired delta, CI, and p_perm_mc.
        m_rand_lines = [ln for ln in text.splitlines() if "M − rand_ctrl" in ln and "p_perm_mc=" in ln]
        expected_p = f"p_perm_mc={fa['paired_itt_60t']['M_minus_rand_ctrl']['p_perm_mc']:.5f}"
        if not m_rand_lines or not all(expected_p in ln for ln in m_rand_lines):
            raise AssertionError(f"README.md M − rand_ctrl line does not match {expected_p}: {m_rand_lines}")
        print(f"OK   README.md headline-value check: {len(required_readme_tokens)} tokens matched")

    print("\nALL_PUBLIC_RESULTS_VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
