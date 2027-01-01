# Lamarck Research

**Curated, anonymized public research mirror for Lamarck** — reproducible experiment summaries, statistical controls, verifier-integrity audits, and standalone verification tooling from evaluating and specializing locally operated AI agents.

> **Status:** Active Experimental Research (program started December 30, 2026).  
> Every figure in this repository is backed by committed JSON artifacts under [`results/`](results/) and verified mechanically by [`scripts/verify_public_results.py`](scripts/verify_public_results.py). Positive, negative, null, and invalidated results are all preserved transparently.

---

## Why This Matters: Self-Correcting Autonomous Research Controls in Action

In an autonomous, agent-assisted research ensemble — where AI agents handle the bulk of implementation, experimentation, and adversarial peer review under human PI direction — **the single biggest risk isn't model failure, it's shipping a flattering false positive.**

The headline result of Lamarck so far is that **our own methodological controls caught and killed our own best-looking result before any checkpoint left the lab:**

1. **Harbor’s HumanEvalFix adapter let models change the checks used to score their own answers.** [Harbor PR #1720](https://github.com/harbor-framework/harbor/pull/1720) previously documented this bug. Lamarck used the affected Harbor tasks and independently measured the impact. Of 89 reported passes for the **untouched frozen `Granite 4.1 3B` base model**, we reconstructed 88. Checks were modified or deleted in **`41/88` (`46.59%`)**. When we reran the original checks, **`16/88` (`18.18%`)** failed. Only those failures count as false passes. The corresponding [audit rates](results/loop05/r012_hef_tampering_audit.json) were `11.25%` for the random LoRA control, `1.02%` for 30B `Glimmer` and `0.91%` for 35B `Qwen4`.
2. **A tempting false headline appeared.** Multi-domain `granite-v1` initially beat the exact `ΔW`-matched random LoRA control by **`+12.50 pp` (`p=0.00870`)** on unhardened `HumanEvalFix` — a result that would have looked publishable under weaker evaluation hygiene.
3. **Our pre-publication controls caught it immediately.** Requiring both an **exact `ΔW`-matched random LoRA control** and an **unseen `LiveCodeBench` transfer gate** (`15.8%` vs `20.4%`) flagged the split and triggered a full 3-domain verifier-integrity audit — exposing **`65/133` (`48.87%`)** modified/deleted checks / **`33/133` (`24.81%`)** false passes among reconstructed training passes and **`57/103` (`55.34%`)** modified/deleted checks / **`30/103` (`29.13%`)** false passes among reconstructed `granite-v1` eval passes. *(Earlier pre-flight audits caught two more upstream defects before they corrupted conclusions: `private_test_cases` leaking into `LiveCodeBench release_v6` agent configs, and a `0/15` silent-pass grader bug in upstream `SWE-Gym`.)*
4. **We replaced the grader for our runs, withdrew the performance claim and kept the model private.** We built an IPC-isolated hardened grader v2 (`60/60` canonical oracles pass, `10/10` adversarial exploits blocked, `31/31` local-vs-remote parity), re-ran all 4 arms under preregistration (`32.50%` vs `29.17%` random control, `CI95 [−2.50, +9.17]`, `p_perm_mc=0.34328` at `1.79×` input tokens), kept `granite-v1` private, and published the entire audit trail here.

---

## Plain-English Summary

**What worked:**
- Adopting proven upstream building blocks (`Harbor` task folders, `NVIDIA NeMo Gym`, `Pi`, `CNCF Agent Substrate` gVisor sandboxes, `vLLM`, and `PEFT`/LoRA) replaced ~62k LOC of custom scaffolding and made full evaluate → train → re-evaluate loops fast and repeatable.
- Zero-training interventions delivered real gains: a simple test-and-repair `SKILL.md` lifted `Granite 4.1 3B` on `EvoEval` (`+10.3 pp`) and `HumanEvalFix` (unhardened `+5.8 pp`, hardened `+1.7 pp`), and isolated public-only test-time verification (`k=4`) lifted `LiveCodeBench` from `11.7%` → `28.3%` (base) and `11.7%` → `31.7%` (base+skill), recovering `90.9%` and `92.3%` of incremental oracle headroom with zero weight updates.
- On `Muse-Glimmer-1.5-30B` (`EvoEval`), official `NVFP4` matched full `BF16 TP=1` exactly (`66.0%` vs `66.0%` ITT, `95% CI [−5.0, +5.0]`, `p=1.0`) while using half the VRAM and half as many upstream timeouts (`7` vs `14`).
- Mechanical integrity audits caught severe upstream/harness bugs *before* publishing any bad checkpoint: a `0/15` silent-pass bug in upstream `SWE-Gym` (kept on hold), `private_test_cases` leaking in `LiveCodeBench release_v6` (stripped and verified), and editable scoring checks in [Harbor PR #1720](https://github.com/harbor-framework/harbor/pull/1720) (HumanEvalFix).

**What broke and why:**
- **Loop 01–02 narrow LoRA:** Training on one narrow benchmark lifted `EvoEval` (`+14.3 pp`) while dropping `−11.7 pp` on `HumanEvalFix`. A second narrow LoRA (`Arm E`) collapsed to `0/240` (`0.0%`) on `HumanEvalFix` due to prompt-dependent `<tool_call>` suppression caused by single-domain Turn-1 `write` bias, `19` literal unparsed `<tool_call>` strings, and a leftover `<addendum>` tag mismatch. Cleaning those traces alone recovered `0.0%` → `34.2%` with zero `HumanEvalFix` training examples.
- **Loop 05 measured the impact of the Harbor adapter bug ([Harbor PR #1720](https://github.com/harbor-framework/harbor/pull/1720)).** All `60/60` Harbor `humanevalfix/eval` verifiers executed `/workspace/Python__<N>.py` directly, where `def check(...)` lived in the agent-editable file. Auditing all `13` evaluation arms plus our multi-domain `v1` adapter's training data revealed **`24.81%` (`33/133`) false passes in the training data** and **`29.13%` (`30/103`) in `v1`'s eval rollouts**. Re-running a preregistered 4-arm evaluation on our new **IPC-isolated hardened grader v2** (`60/60` canonical oracles pass, `10/10` adversarial exploits blocked, `31/31` local-vs-remote parity) collapsed `v1`'s apparent `+12.50 pp` gain over the exact `ΔW`-matched random LoRA control to a statistically inconclusive difference (`32.50%` vs `29.17%` random, `32.08%` `SKILL.md`, `30.42%` base; every 95% CI spans zero) while using `1.79×` more input tokens.

**Single clearest next step:**
- Keep the `granite-v1` adapter **private / unpublished**, and train `granite-v2` on a clean, deduplicated public Hugging Face streaming dataset mix (zero tampered `HumanEvalFix` traces), evaluated on hardened `HumanEvalFix` v2, exact `ΔW`-matched random LoRA controls, and an untouched 4th confirmation benchmark (`BigCodeBench-Hard`).

---

## Lineage: How We Got Here

This repository is the public research arc from our recent series of experiments:

1. **`Gauss` & [`wsp-quantum`](https://github.com/Mad-Deecent/wsp-quantum):** Isolated worker agents with execution telemetry as first-class data, plus candid `META_NOTES.md` observations alongside code and results.
2. **`wsp-evolve`, `evoswarm`, & `wsp-bench`:** Separate prototypes exploring zero-training weight-space LoRA cartridges, multi-agent swarms, and evolutionary coding benchmarks.
3. **[`wsp-workbench`](https://github.com/Mad-Deecent/wsp-workbench):** Consolidated the prototypes with ADRs, PR-first peer review, `config_sha256` pinning, zero-leak audits, and spectrum-matched random controls — until a dependency audit showed ~62k LOC of bespoke orchestration getting in the way of experiments.
4. **`Lamarck` (from December 30, 2026):** Clean fresh start keeping the methodology and statistical discipline while dropping custom orchestration in favor of upstream `Harbor`, `NVIDIA NeMo Gym`, `Pi`, `gke-labs/env-rl` on `CNCF Agent Substrate`, `vLLM`, and `PEFT`/LoRA.

See [`META_NOTES.md`](META_NOTES.md) for candid human observations on steering Lamarck through the first two days of loops (note: `META_NOTES.md` was written on 2026-12-31 right before the `Muse-Glimmer BF16 TP=1` run completed and before our audit of Harbor’s `HumanEvalFix` verifier landed).

---

## Verified Results Summary

### 1. Loop 01–02: `Granite 4.1 3B` — Prompt Skill vs. Narrow LoRA

*Source:* [`results/loop02/loop02_summary.json`](results/loop02/loop02_summary.json) · *Caveat:* `EvoEval` is iterative dev (`50×8`). `HumanEvalFix` rows below are **original unhardened verifier** scores preserved for transparency — see Section 4 for hardened v2 re-evaluation.

| Arm | `EvoEval` `p@1` | `EvoEval` `p@4` | `EvoEval` `p@8` | `EvoEval` `bash` | `HEF` (orig) `p@1` | `HEF` (orig) `p@4` | `HEF` `bash` |
|---|---|---|---|---|---|---|---|
| **A** — Frozen base | `32.5%` | `51.1%` | `54.0%` | `1.8%` | `37.1%` | `70.0%` | `90.4%` |
| **B** — Base + `SKILL.md` | `42.8%` | `56.4%` | `62.0%` | `56.5%` | `42.9%` | `68.3%` | `98.8%` |
| **C** — Loop 01 LoRA | `46.8%` | `58.5%` | `62.0%` | `0.0%` | `25.4%` | `50.0%` | `50.4%` |
| **D** — Loop 01 LoRA + `SKILL.md` | `46.0%` | `56.6%` | `58.0%` | `37.8%` | `30.0%` | `60.0%` | `85.4%` |
| **E** — Loop 02 TR LoRA (no skill) | `43.3%` | `57.0%` | `62.0%` | `83.8%` | **`0.0%`** | **`0.0%`** | `0.0%` |

*(Loop 01 erratum: exact two-sided McNemar sign test for `+7/−3` on `EvoEval` `n=50` is **`p = 0.34375`**. Loop 02 erratum: frozen Granite `EvoEval` `pass@8` is **`54.0%`**, not `62.0%`.)*

### 2. Loop 03: Root-Cause Fix, Multi-Domain SFT, `Qwen4-35B-A3B` Reference & Public TTV

*Sources:* [`results/loop03/r007_granite_analysis.json`](results/loop03/r007_granite_analysis.json) · [`results/loop03/r007_qwen4_lcb.json`](results/loop03/r007_qwen4_lcb.json) · [`results/loop03/qwen4_reference_summary.json`](results/loop03/qwen4_reference_summary.json) · [`results/loop03/r007_ttv_full.json`](results/loop03/r007_ttv_full.json)

| Arm | `EvoEval` (`50×4`) | `HEF` orig (`60×4`) | `LCB release_v6` (`60×4`) | 3-Domain Macro `p@1` |
|---|---|---|---|---|
| **A** — Granite base | `32.5%` | `37.1%` | `17.1%` | `28.9%` |
| **B** — Granite + `SKILL.md` | `43.5%` | `42.9%` | `18.3%` | `34.9%` |
| **EvoClean** — cleaned Evo-only LoRA | `41.0%` | `34.2%` | — | — |
| **M** — Multi-domain LoRA `v1` | `44.0%` | `46.7%`* | `15.8%` | `35.5%`* |
| **F** — Evolved skill `v1` | `43.5%` | `34.6%` | `16.7%` | `31.6%` |
| **P** — `M` + Evolved skill `v1` | `42.0%` | `40.4%` | `15.8%` | `32.8%` |
| **Qwen4Ref** — `Qwen4-35B-A3B` (`NVFP4`) | `66.0%` | `100.0%` | `83.8%` | `83.3%` |

*\*`HEF` orig scores are superseded by the hardened v2 re-evaluation in Section 4.*

**Isolated public-only test-time verification (TTV, `k=4` pools, zero hidden tests):**
- `LiveCodeBench`: `A` `11.7%` → **`28.3%`** (`oracle 30.0%`), `B` `11.7%` → **`31.7%`** (`oracle 33.3%`), `M` `23.3%` → `26.7%` (`oracle 31.7%`), `Qwen4Ref` `81.7%` → `85.0%` (`oracle 86.7%`).
- `HumanEvalFix` (orig): `M` `45.0%` → `60.0%` (`oracle 66.7%`), `A` `48.3%` → `38.3%` (`oracle 70.0%` — selector failure flagged for follow-up).

### 3. Loop 04: `Muse-Glimmer-1.5-30B` — `NVFP4` vs `BF16` & `SWE-Gym` Audit

*Sources:* [`results/loop04/nvfp4_baseline_summary.json`](results/loop04/nvfp4_baseline_summary.json) · [`results/loop04/bf16_tp2_evoeval_partial_failfast.json`](results/loop04/bf16_tp2_evoeval_partial_failfast.json) · [`results/loop04/r010_bf16_tp1_evoeval_summary.json`](results/loop04/r010_bf16_tp1_evoeval_summary.json) · [`results/loop04/swegym_lite_inventory.json`](results/loop04/swegym_lite_inventory.json)

| Model / Eval | `EvoEval` `p@1` (`p@k`) | `HEF` orig `p@1` (`p@k`) | `LCB` `p@1` (`p@k`) | Notes |
|---|---|---|---|---|
| **Glimmer `NVFP4` (`TP=1`)** | `66.0%` (`72.0%`, `k=2`) | `95.0%` (`98.3%`, `k=2`) | `77.5%` (`80.0%`, `k=2`) | `7` / `8` / `28` upstream `~299s` timeouts |
| **Glimmer `BF16` (`TP=2`, partial)** | `51.1%` (`45/100`, stopped) | — | — | Cross-GPU MIG `SHM/direct` bottleneck (`24.4%` timeouts) |
| **Glimmer `BF16` (`TP=1`, whole GPU)** | `66.0%` ITT (`68.0%`, `k=2`) | — | — | `99/100` obs (`14` timeouts, `1` masked). Paired vs `NVFP4`: **`0.00 pp`, `CI95 [−5.0, +5.0]`, `p=1.0`** |
| **Qwen4Ref (`NVFP4`, `k=4`)** | `66.0%` (`76.0%`) | `100.0%` (`100.0%`) | `83.8%` (`86.7%`) | `2.0–2.9×` more input tokens on `LCB`/`HEF` |

### 4. Loop 05: Exact `ΔW` Random Control, `HumanEvalFix` Verifier-Integrity Audit & Hardened v2 Re-Eval

*Sources:* [`results/loop05/r012_rand_ctrl_summary.json`](results/loop05/r012_rand_ctrl_summary.json) · [`results/loop05/r012_hef_tampering_audit.json`](results/loop05/r012_hef_tampering_audit.json) · [`results/loop05/r012_hef_hardened_v2_report.json`](results/loop05/r012_hef_hardened_v2_report.json) · [`results/loop05/r012_grader_parity_matrix.json`](results/loop05/r012_grader_parity_matrix.json) · [`results/loop05/r012_hef_hardened_4arm_summary.json`](results/loop05/r012_hef_hardened_4arm_summary.json)

**Initial unhardened 3-domain comparison (`granite-v1` vs exact `ΔW`-matched Haar random LoRA `seed=42`, `max_dw_frob_rel_err=1.36e-4` after `bfloat16` reload):**
- `EvoEval`: `M` `44.0%` vs `rand_ctrl` `36.5%` (`+7.50 pp`, `CI95 [−0.5, +16.0]`, `p=0.10655`).
- `LiveCodeBench`: `M` `15.8%` vs `rand_ctrl` **`20.4%`** (`−4.58 pp`, `CI95 [−9.58, +0.42]`, `p=0.12250`; `8` masked sandbox errors, `CC=21.12%` unmasked / `20.78%` excl. incomplete).
- `HumanEvalFix` *(unhardened)*: `M` `46.7%` vs `rand_ctrl` `34.2%` (`+12.50 pp`, `CI95 [+4.17, +21.25]`, `p=0.00870`) — **this apparent win triggered the audit below.**

**Where the defect originated.** [Harbor PR #1720](https://github.com/harbor-framework/harbor/pull/1720) documents the same failure in Harbor’s HumanEvalFix adapter and explains how the original benchmark supplied its own tests. The [Harbor adapter](https://github.com/harbor-framework/adapters/blob/98aeadc6cba097806ea8f11b1f0f23cf2eff981c/src/humanevalfix/adapter.py#L97-L106) put the checks in the file the model was asked to repair. For example, Harbor’s published [Python-0 starter](https://github.com/harbor-framework/harbor-datasets/blob/37db108843a49bb31a592e37a75e2c40dc3f9749/datasets/humanevalfix/python-0/environment/workspace/Python__0.py#L19-L28) contains both the assertions and the call to `check`. Its [verifier](https://github.com/harbor-framework/harbor-datasets/blob/37db108843a49bb31a592e37a75e2c40dc3f9749/datasets/humanevalfix/python-0/tests/test_outputs.py#L8-L22) runs that same file. Removing the call alone lets the buggy implementation pass. See [Harbor Adapters #190](https://github.com/harbor-framework/adapters/pull/190) and [Harbor Datasets #234](https://github.com/harbor-framework/harbor-datasets/pull/234) for proposed changes to the adapter and distributed tasks.

**What Lamarck measured.** Across 13 evaluation arms, we reconstructed 1,060 of 1,224 reported passes. We excluded 150 ambiguous shell edits and 14 failed reconstructions. Checks changed or disappeared in 422 cases. In a separate test, 157 of the 1,060 reconstructed solutions (14.81%) failed the original checks. An edit alone establishes neither an incorrect answer nor intent. The rates below use reconstructed reported passes within each group.


- `loop03_hef_train_skill` (`M`'s SFT training data): **`33/133` (`24.81%`)** false passes (`51` modified, `14` deleted).
- `loop03_M` (`granite-v1`): **`30/103` (`29.13%`)** false passes (`49` modified, `8` deleted).
- Baselines & controls: `A` `16/88` (`18.18%`), `B` `16/93` (`17.20%`), `rand_ctrl` `9/80` (`11.25%`), `Glimmer_NVFP4` `1/98` (`1.02%`), `Qwen4Ref` `2/220` (`0.91%`).

**Lamarck’s IPC-isolated `humanevalfix_hardened/eval` v2 re-evaluation**

Our [local grader](scripts/harden_humanevalfix.py) keeps the checks visible in the starter file. Only the verifier’s independent copy determines the score. This evaluates repair with visible tests.
- Candidate executes in a separate `python -I -B` subprocess over dedicated `os.pipe()` FDs using pure type-tagged JSON; canonical `check(proxy)` stays inside the parent verifier with frozen task helpers (`poly`, `encode_cyclic`).
- **`60/60`** canonical oracles PASS · **`10/10`** adversarial exploits BLOCKED · **`31/31`** remote-vs-local parity checks MATCH (`0` mismatches).

**Preregistered 4-arm re-evaluation on hardened `HumanEvalFix` v2 (`954/960` observed, `mask=0`, `tmo=0`, `mr=0`, `tag=0`):**

| Arm | Obs / Exp | `ITT` `p@1` | `CC` `p@1` | `p@4` | Mean Input Tokens | Mean Latency |
|---|---|---|---|---|---|---|
| **A** — Frozen base | `240/240` | `30.42%` (`73/240`) | `30.42%` | `43.33%` | `23,143` | `22.4s` |
| **B** — Base + `SKILL.md` | `238/240` (`python-123` −2) | `32.08%` (`77/240`) | `32.35%` | `50.00%` | `34,078` | `30.4s` |
| **M** — `granite-v1` LoRA | `236/240` (`python-123` −4) | `32.50%` (`78/240`) | `33.05%` | `46.67%` | **`41,341`** (`1.79× A`) | `37.9s` |
| **rand_ctrl** — Exact `ΔW` (`seed=42`) | `240/240` | `29.17%` (`70/240`) | `29.17%` | `48.33%` | `24,648` | `26.6s` |

Every paired 60-task `ITT` contrast spans zero:
- `M − rand_ctrl`: **`+3.33 pp`** (`CI95 [−2.50, +9.17]`, `p_perm_mc=0.34328`, `p_sign_exact=0.52347`, `W/L/T=[13, 9, 38]`)
- `M − B`: **`+0.42 pp`** (`CI95 [−6.25, +7.50]`, `p_perm_mc=1.00000`, `W/L/T=[10, 12, 38]`)
- `M − A`: **`+2.08 pp`** (`CI95 [−3.75, +8.33]`, `p_perm_mc=0.58657`, `W/L/T=[9, 9, 42]`)
- `B − rand_ctrl`: **`+2.92 pp`** (`CI95 [−3.75, +10.00]`, `p_perm_mc=0.48758`, `W/L/T=[12, 10, 38]`)
- `B − A`: **`+1.67 pp`** (`CI95 [−4.58, +8.33]`, `p_perm_mc=0.70341`, `W/L/T=[11, 11, 38]`)
- `rand_ctrl − A`: **`−1.25 pp`** (`CI95 [−6.25, +3.75]`, `p_perm_mc=0.75321`, `W/L/T=[10, 12, 38]`)

### 5. Deterministic Research-Audit Grader (`R011-A` `v0.4` RC3, Frozen)

*Sources:* [`results/r011_audit_suite/v03_vs_v04_regression.json`](results/r011_audit_suite/v03_vs_v04_regression.json) · [`results/r011_audit_suite/rc3_boundary_checks.json`](results/r011_audit_suite/rc3_boundary_checks.json) · [`results/r011_audit_suite/v04_rc3_freeze_manifest.json`](results/r011_audit_suite/v04_rc3_freeze_manifest.json) · [`audit_suite/`](audit_suite/)

- Candidate `grader_v04.py` RC3 improved isolated regression agreement from `v0.3` **`91/105`** (`14/41` false rejects, `0/64` false accepts) to **`105/105`** (`0/41` false rejects, `0/64` false accepts), while the contradiction-guard ablation dropped to **`99/105`** (`6/64` false accepts).
- Release acceptance remains **`HOLD`** pending an unexposed fresh holdout fixture author.

---

## Repository Structure

| Path | Contents |
|---|---|
| `results/` | Verified, sanitized JSON artifacts across Loops 01–05 and `R011-A` |
| `scripts/verify_public_results.py` | Zero-dependency checker validating every headline metric against `results/` |
| `scripts/make_random_lora_control.py` | Standalone `float64` QR/SVD exact `ΔW`-matched Haar random LoRA generator |
| `scripts/audit_rollouts.py` | Rollout completeness, masking, timeout, and task-ID alignment auditor |
| `scripts/harden_humanevalfix.py` | IPC-isolated `HumanEvalFix` hardened verifier v2 builder |
| `audit_suite/` | Self-contained `R011-A` deterministic research-audit suite & `v0.4` RC3 grader |
| `docs/dataset_candidates.md` | Live-verified catalog of 30 public Hugging Face candidate datasets |
| `META_NOTES.md` | Candid human observations on the meta-experiment and process drift |

---

## Local Verification (Zero GPU Required)

```bash
# 1. Verify every README headline metric directly against committed JSON artifacts
python3 scripts/verify_public_results.py

# 2. Check the standalone random LoRA control script CLI
python3 scripts/make_random_lora_control.py --help

# 3. Run the deterministic R011-A audit suite & v0.3 vs v0.4 RC3 regression checks
python3 audit_suite/verify_suite.py
python3 audit_suite/compare_v03_v04.py
```

---

## AI Assistance & Provenance Disclosure

- **Program origin:** December 30, 2026.
- **Human Principal Investigator:** Directed mission scope, experimental priorities, pushback on assumptions, benchmark selection, and publication boundaries (see [`META_NOTES.md`](META_NOTES.md)).
- **Autonomous engineering & peer-review assistants:** Implemented harnesses, statistical scripts, PRs, verifier audits, and adversarial code/methodology reviews under human direction.
- **Experimental subject models (evaluated, not orchestrating research):** `IBM Granite 4.1 3B`, `Qwen4-35B-A3B` (`NVFP4`), and `Muse-Glimmer-1.5-30B` (`NVFP4` and `BF16`).
- **Publication hygiene:** All files in this public mirror are staged from a clean export with zero private repository history, zero internal hostnames/paths/credentials, and an automated leak-audit gate requiring `0` hits before pushing. No model weight binaries (`.safetensors`, `.bin`, `.pt`, `.gguf`) are committed.

---

## License

Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
