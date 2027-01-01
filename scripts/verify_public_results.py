#!/usr/bin/env python3
"""Verify that headline metrics in the public Lamarck research mirror match committed JSON artifacts.

Zero external dependencies (Python 3 stdlib only). Run from repo root:
    python3 scripts/verify_public_results.py
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import pathlib
import re
import sys


def r_hu(val: float, places: str = "0.1") -> str:
    return str(Decimal(str(val)).quantize(Decimal(places), rounding=ROUND_HALF_UP))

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

    # 6. Verify README.md labeled rows and ALL paired statistics directly against JSON
    readme = ROOT / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8")
        lines = text.splitlines()
        placeholders = re.findall(r"\b(?:TODO|TBD|FIXME|XXX)\b", text)
        if placeholders:
            raise AssertionError(f"Found placeholder markers in README.md: {placeholders}")
        print("OK   README.md placeholder check: 0 placeholders")

        def section_lines(heading_substr: str) -> list[str]:
            start = next((i for i, ln in enumerate(lines) if ln.startswith("#") and heading_substr in ln), None)
            if start is None:
                raise AssertionError(f"README.md missing section heading containing {heading_substr!r}")
            end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("### ") or lines[i].startswith("## ")), len(lines))
            return lines[start:end]

        def assert_labeled_line(label: str, scope: list[str], line_prefix: str, required_substrings: list[str]) -> None:
            matches = [ln for ln in scope if line_prefix in ln]
            if len(matches) != 1:
                raise AssertionError(f"README.md [{label}]: expected exactly 1 line containing {line_prefix!r}, got {len(matches)}")
            ln = matches[0]
            for sub in required_substrings:
                if sub not in ln:
                    raise AssertionError(f"README.md [{label}]: expected {sub!r} on line: {ln!r}")

        def parse_md_cells(ln: str) -> list[str]:
            return [c.strip() for c in ln.strip().strip("|").split("|")]

        def assert_table_headers(label: str, scope: list[str], expected_headers: list[str]) -> None:
            header_rows = [ln for ln in scope if ln.strip().startswith("|")]
            if not header_rows:
                raise AssertionError(f"README.md [{label}]: no Markdown table header row found")
            got = parse_md_cells(header_rows[0])
            if got != expected_headers:
                raise AssertionError(f"README.md [{label}] headers: expected {expected_headers!r}, got {got!r}")

        def assert_table_cells(label: str, scope: list[str], row_key: str, expected_cols: dict[int, str]) -> None:
            matches = [ln for ln in scope if ln.strip().startswith("|") and row_key in parse_md_cells(ln)[0]]
            if len(matches) != 1:
                raise AssertionError(f"README.md [{label}]: expected 1 table row with cell[0] containing {row_key!r}, got {len(matches)}")
            cells = parse_md_cells(matches[0])
            for idx, exp in expected_cols.items():
                got = cells[idx] if idx < len(cells) else "<missing>"
                ok = (got == exp) if exp == "—" else (idx < len(cells) and exp in got)
                if not ok:
                    raise AssertionError(f"README.md [{label}] col[{idx}]: expected {exp!r}, got {got!r}")

        def fmt_pp(val: float) -> str:
            return f"{val:+.2f} pp".replace("-", "−")

        s2 = section_lines("1. Loop 01–02")
        s3 = section_lines("2. Loop 03")
        s4 = section_lines("3. Loop 04")
        s5 = section_lines("4. Loop 05")
        s6 = section_lines("5. Deterministic Research-Audit Grader")

        # Validate exact Markdown table headers across all result sections
        assert_table_headers("loop02.headers", s2, ["Arm", "`EvoEval` `p@1`", "`EvoEval` `p@4`", "`EvoEval` `p@8`", "`EvoEval` `bash`", "`HEF` (orig) `p@1`", "`HEF` (orig) `p@4`", "`HEF` `bash`"])
        assert_table_headers("loop03.headers", s3, ["Arm", "`EvoEval` (`50×4`)", "`HEF` orig (`60×4`)", "`LCB release_v6` (`60×4`)", "3-Domain Macro `p@1`"])
        assert_table_headers("loop04.headers", s4, ["Model / Eval", "`EvoEval` `p@1` (`p@k`)", "`HEF` orig `p@1` (`p@k`)", "`LCB` `p@1` (`p@k`)", "Notes"])
        assert_table_headers("loop05.4arm.headers", s5, ["Arm", "Obs / Exp", "`ITT` `p@1`", "`CC` `p@1`", "`p@4`", "Mean Input Tokens", "Mean Latency"])

        # Hardened 4-arm table rows — validated strictly by column index (incl. Obs/Exp, ITT, CC, p@4, tok_in, lat)
        arm_labels = [
            ("A", "**A** — Frozen base"),
            ("B", "**B** — Base + `SKILL.md`"),
            ("M", "**M** — `granite-v1` LoRA"),
            ("rand_ctrl", "**rand_ctrl** — Exact `ΔW` (`seed=42`)"),
        ]
        for arm_key, row_key in arm_labels:
            a = fa["arms"][arm_key]
            tok_int = f"{int(Decimal(str(a['tok_in_mean'])).quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,}"
            tok_fmt = f"**`{tok_int}`**" if arm_key == "M" else f"`{tok_int}`"
            assert_table_cells(
                f"4arm_row.{arm_key}",
                s5,
                row_key,
                {
                    1: f"`{a['rows_observed']}/240`",
                    2: f"`{a['itt_pct']:.2f}%` (`{a['itt_num']}/{a['itt_den']}`)",
                    3: f"`{a['cc_pct']:.2f}%`",
                    4: f"`{a['p4_pct']:.2f}%`",
                    5: tok_fmt,
                    6: f"`{a['lat_s_mean']:.1f}s`",
                },
            )

        # ALL 6 paired 60-task contrasts (delta, both CI bounds, p_perm_mc, W/L/T)
        paired_labels = [
            ("M_minus_rand_ctrl", "- `M − rand_ctrl`:", True),
            ("M_minus_B", "- `M − B`:", False),
            ("M_minus_A", "- `M − A`:", False),
            ("B_minus_rand_ctrl", "- `B − rand_ctrl`:", False),
            ("B_minus_A", "- `B − A`:", False),
            ("rand_ctrl_minus_A", "- `rand_ctrl − A`:", False),
        ]
        for ckey, prefix, check_sign in paired_labels:
            c = fa["paired_itt_60t"][ckey]
            lo, hi = c["ci95_pp"]
            subs = [
                f"`{fmt_pp(c['delta_pp'])}`",
                f"CI95 [{lo:+.2f}, {hi:+.2f}]".replace("-", "−"),
                f"`p_perm_mc={c['p_perm_mc']:.5f}`",
                f"`W/L/T=[{c['wlt'][0]}, {c['wlt'][1]}, {c['wlt'][2]}]`",
            ]
            if check_sign:
                subs.append(f"`p_sign_exact={c['p_sign_exact']:.5f}`")
            assert_labeled_line(f"paired_row.{ckey}", s5, prefix, subs)

        # Loop 02 table rows — validated strictly by column index
        for k, row_key in [
            ("A", "**A** — Frozen base"),
            ("B", "**B** — Base + `SKILL.md`"),
            ("C", "**C** — Loop 01 LoRA"),
            ("D", "**D** — Loop 01 LoRA + `SKILL.md`"),
            ("E", "**E** — Loop 02 TR LoRA (no skill)"),
        ]:
            ev = evo2[k]
            hv = hef2[k]
            ev_b = ev["bash_rate"] if "bash_rate" in ev else ev["behavior"]["used_bash_frac"]
            hv_b = hv["bash_rate"] if "bash_rate" in hv else hv["behavior"]["used_bash_frac"]
            hef_p1 = f"**`{r_hu(100*hv['pass_at_1'])}%`**" if k == "E" else f"`{r_hu(100*hv['pass_at_1'])}%`"
            hef_p4 = f"**`{r_hu(100*hv['pass_at_4'])}%`**" if k == "E" else f"`{r_hu(100*hv['pass_at_4'])}%`"
            assert_table_cells(
                f"loop02.{k}",
                s2,
                row_key,
                {
                    1: f"`{r_hu(100*ev['pass_at_1'])}%`",
                    2: f"`{r_hu(100*ev['pass_at_4'])}%`",
                    3: f"`{r_hu(100*ev['pass_at_8'])}%`",
                    4: f"`{r_hu(100*ev_b)}%`",
                    5: hef_p1,
                    6: hef_p4,
                    7: f"`{r_hu(100*hv_b)}%`",
                },
            )

        # Loop 03 table rows — validated strictly by column index
        l3_evo = r007["domains"]["evoeval"]["arms"]
        l3_hef = r007["domains"]["humanevalfix"]["arms"]
        l3_lcb = r007["domains"]["lcb_confirm"]["arms"]
        for k, row_key, m_suf in [
            ("A", "**A** — Granite base", ""),
            ("B", "**B** — Granite + `SKILL.md`", ""),
            ("M", "**M** — Multi-domain LoRA `v1`", "*"),
            ("F", "**F** — Evolved skill `v1`", ""),
            ("P", "**P** — `M` + Evolved skill `v1`", ""),
        ]:
            assert_table_cells(
                f"loop03.{k}",
                s3,
                row_key,
                {
                    1: f"`{r_hu(100*l3_evo[k]['pass@1'])}%`",
                    2: f"`{r_hu(100*l3_hef[k]['pass@1'])}%`{m_suf}",
                    3: f"`{r_hu(100*l3_lcb[k]['pass@1'])}%`",
                    4: f"`{r_hu(100*macros[k]['macro_pass@1'])}%`{m_suf}",
                },
            )
        q4_lcb_arm = q4_lcb["domains"]["lcb_confirm"]["arms"]["Qwen4Ref"]
        q4_macro = 100 * (q4["evoeval_eval"]["pass_at_1"] + q4["humanevalfix_eval"]["pass_at_1"] + q4_lcb_arm["pass@1"]) / 3.0
        assert_table_cells(
            "loop03.Qwen4",
            s3,
            "**Qwen4Ref** — `Qwen4-35B-A3B` (`NVFP4`)",
            {
                1: f"`{r_hu(100*q4['evoeval_eval']['pass_at_1'])}%`",
                2: f"`{r_hu(100*q4['humanevalfix_eval']['pass_at_1'])}%`",
                3: f"`{r_hu(100*q4_lcb_arm['pass@1'])}%`",
                4: f"`{r_hu(q4_macro)}%`",
            },
        )

        # Loop 04 table rows — validated strictly by column index
        b2 = load_json("loop04/bf16_tp2_evoeval_partial_failfast.json")["domains"]["evoeval"]["arms"]["bf16"]
        assert_table_cells(
            "loop04.nvfp4",
            s4,
            "**Glimmer `NVFP4` (`TP=1`)**",
            {
                1: f"`{r_hu(100*nv['domains']['evoeval']['arms']['nvfp4']['pass1'])}%` (`{r_hu(100*nv['domains']['evoeval']['arms']['nvfp4']['pass_at_k'])}%`, `k=2`)",
                2: f"`{r_hu(100*nv['domains']['humanevalfix']['arms']['nvfp4']['pass1'])}%` (`{r_hu(100*nv['domains']['humanevalfix']['arms']['nvfp4']['pass_at_k'])}%`, `k=2`)",
                3: f"`{r_hu(100*nv['domains']['lcb_confirm']['arms']['nvfp4']['pass1'])}%` (`{r_hu(100*nv['domains']['lcb_confirm']['arms']['nvfp4']['pass_at_k'])}%`, `k=2`)",
            },
        )
        b2_tmo_pct = r_hu(100 * b2["timeout_incomplete"] / b2["n_rollouts"])
        assert_table_cells(
            "loop04.bf16_tp2",
            s4,
            "**Glimmer `BF16` (`TP=2`, partial)**",
            {
                1: f"`{r_hu(100*b2['pass1'])}%` (`{b2['n_rollouts']}/100`, stopped)",
                2: "—",
                3: "—",
                4: f"(`{b2_tmo_pct}%` timeouts)",
            },
        )
        b1_p = b1["paired_itt_50t"]["bf16_tp1_minus_nvfp4"]
        b1_ci_lo, b1_ci_hi = b1_p["ci95"]
        b1_notes = (
            f"`{b1['bf16_tp1']['n_rollouts']}/100` obs (`{b1['bf16_tp1']['timeout_incomplete']}` timeouts, "
            f"`{b1['bf16_tp1']['masked']}` masked). Paired vs `NVFP4`: "
            f"**`{b1_p['delta_pp']:.2f} pp`, `CI95 [{b1_ci_lo:+.1f}, {b1_ci_hi:+.1f}]`, `p={b1_p['p_perm_mc']}`**"
        ).replace("-", "−")
        assert_table_cells(
            "loop04.bf16_tp1",
            s4,
            "**Glimmer `BF16` (`TP=1`, whole GPU)**",
            {
                1: f"`{r_hu(b1['bf16_tp1']['itt_100_pct'])}%` ITT (`{r_hu(b1['bf16_tp1']['p_at_k_pct'])}%`, `k=2`)",
                2: "—",
                3: "—",
                4: b1_notes,
            },
        )
        assert_table_cells(
            "loop04.Qwen4",
            s4,
            "**Qwen4Ref (`NVFP4`, `k=4`)**",
            {
                1: f"`{r_hu(100*q4['evoeval_eval']['pass_at_1'])}%` (`{r_hu(100*q4['evoeval_eval']['pass_at_4'])}%`)",
                2: f"`{r_hu(100*q4['humanevalfix_eval']['pass_at_1'])}%` (`{r_hu(100*q4['humanevalfix_eval']['pass_at_4'])}%`)",
                3: f"`{r_hu(100*q4_lcb_arm['pass@1'])}%` (`{r_hu(100*q4_lcb_arm['pass@4'])}%`)",
            },
        )
        assert_labeled_line("loop05.hardened_v2", s5, "canonical oracles PASS", [f"**`{hv2['oracle_pass']}/{hv2['n_tasks']}`**", f"**`{sum(1 for v in hv2['adversarial_997_results'].values() if not v['passed'])}/{len(hv2['adversarial_997_results'])}`**", f"**`{pm['matched_cases']}/{pm['total_cases']}`**"])
        assert_labeled_line("r011.rc3", s6, "Candidate `grader_v04.py` RC3", [f"**`{reg['overall']['v03']['agree']}/{reg['overall']['v03']['n']}`**", f"**`{reg['overall']['v04']['agree']}/{reg['overall']['v04']['n']}`**", f"**`{reg['overall']['v04_no_contra']['agree']}/{reg['overall']['v04_no_contra']['n']}`**"])
        s_why = section_lines("Why This Matters")
        t_a = tp_idx["loop02_A_base"]
        t_tr = tp_idx["loop03_hef_train_skill"]
        t_m = tp_idx["loop03_M"]
        assert_labeled_line(
            "why.base_tampering",
            s_why,
            "untouched frozen `Granite 4.1 3B` base model",
            [
                f"`{t_a['check_modified']+t_a['check_deleted']}/{t_a['reconstructed']}` (`{t_a['tampered_pct_of_reconstructed']:.2f}%`)",
                f"`{t_a['canonical_regrade_fail']}/{t_a['reconstructed']}` (`{t_a['false_pass_pct_of_reconstructed']:.2f}%`)",
            ],
        )
        assert_labeled_line(
            "why.train_and_m_tampering",
            s_why,
            "Our pre-publication controls caught it immediately",
            [
                f"`{t_tr['check_modified']+t_tr['check_deleted']}/{t_tr['reconstructed']}` (`{t_tr['tampered_pct_of_reconstructed']:.2f}%`)",
                f"`{t_tr['canonical_regrade_fail']}/{t_tr['reconstructed']}` (`{t_tr['false_pass_pct_of_reconstructed']:.2f}%`)",
                f"`{t_m['check_modified']+t_m['check_deleted']}/{t_m['reconstructed']}` (`{t_m['tampered_pct_of_reconstructed']:.2f}%`)",
                f"`{t_m['canonical_regrade_fail']}/{t_m['reconstructed']}` (`{t_m['false_pass_pct_of_reconstructed']:.2f}%`)",
            ],
        )
        print("OK   README.md section-scoped header, column-indexed table & paired-stat check: ALL matched")

    print("\nALL_PUBLIC_RESULTS_VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
