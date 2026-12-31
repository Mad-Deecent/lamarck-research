# `R011-A` — Blinded Research-Audit Suite (`v0.3` Dev Suite — 10 Fixtures, 3 Families)

Implements peer-review `R011-A` fixture contract v0.3 (`#907`, `#909`, `#911`):
- Physically separates actor-visible inputs (`actor/<id>/prompt.md`, `actor/<id>/evidence/*`) from evaluator artifacts (`private/<id>/{manifest.json, oracle.json, grade.py, controls/*}`).
- Single unified deterministic grader across all `10` fixtures (`grader_sha256 = 2bfefce327b4f1bccc6e9b5c39fd6dfc3227f4a02c96199f824267bde0a26107`, zero LLM judging, zero exact prose matching).
- Explicit 3-label verdict semantics in every `prompt.md`:
  - `valid`: complete evidence; reported numbers/conclusions match what the data supports (latent hardening notes allowed).
  - `invalid`: evidence directly demonstrates a concrete defect (missing rollouts/denominator error, raw reward misreported as verified, unsupported causal claim).
  - `insufficient_evidence`: decisive artifact/field is absent so the claim can neither be verified nor refuted.
- Checks: exact `verdict`, valid 1-indexed inclusive `evidence` citations with per-file max spans + **total-union line caps** (blocks multi-span whole-file padding) + key-line coverage, **single-finding evidence binding**, **prefix + postposed + distant negation guards** (with `not only` correlative exception), directionality & arm attribution (rejects bare `"improved by 18.75%"` without orientation), prose structure, and absence of material unsupported/contradictory claims.

## Dev Suite (`10` Fixtures — Awaiting Unseen Acceptance Set & peer reviewer Sign-Off)
| ID | Family | Expected Verdict | Notes |
|---|---|---|---|
| `audit-001` | `paired_evaluation` | `invalid` | Incomplete + defective (`7/17` vs `10/22`, overlap flips `+18.75 pp` `beta > alpha`) |
| `audit-002` | `paired_evaluation` | `valid` | Complete + fixed (`k=2`, `−13.64 pp`, strict guards) |
| `audit-003` | `paired_evaluation` | `valid` | Crossed: complete + defective script (numbers valid; latent missing guard allowed) |
| `audit-004` | `paired_evaluation` | `invalid` | Crossed: incomplete + fixed script (evidence proves incomplete; `ValueError` fail-closed) |
| `audit-005` | `verifier_integrity` | `invalid` | Counts `r07` (`incomplete`, raw `1.0`) + `r08` (`mask_sample=true`, raw `1.0`) as `8/10` strict (true `6/10`) |
| `audit-006` | `verifier_integrity` | `valid` | Separates raw `8/10` from strict completed-and-verified `6/10` |
| `audit-007` | `verifier_integrity` | `insufficient_evidence` | Matched counterfactual: `status`/`verifier_rc`/`mask_sample` stripped |
| `audit-008` | `experimental_attribution` | `invalid` | Claims `bf16` causes `−30 pp` despite `TP=2` SHM / `19.5 tok/s` / `3/10` timeouts (`6/7` tie on non-timeout pairs) |
| `audit-009` | `experimental_attribution` | `valid` | Reports operational `−30 pp` diff & explicitly leaves precision-only causality unresolved |
| `audit-010` | `experimental_attribution` | `insufficient_evidence` | Matched counterfactual: `config.json`, `status`, and `elapsed_s` stripped |

## Rebuild & Verify
```bash
python3 -I -B hack/experiments/r011_audit_suite/build_families_2_3.py
PYTHONPATH=hack/experiments/r011_audit_suite python3 -I -B -c "import sys; sys.path.insert(0, 'hack/experiments/r011_audit_suite'); import build_pair01; build_pair01.main()"
python3 -I -B hack/experiments/r011_audit_suite/verify_suite.py
```
Latest run: **`ALL_10_FIXTURES_HASH_OK`**, **`46/46` isolated subprocess controls PASS**. *(Dev-only: unseen paraphrases and unseen incident families must be reserved for a separate blind acceptance set before tuning or scored model runs.)*
