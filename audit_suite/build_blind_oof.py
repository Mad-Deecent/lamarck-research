#!/usr/bin/env python3
"""Build R011-A Blind Out-of-Family Acceptance Pilot (9 fixtures, 3 brand-new families).

Strictly reuses the FROZEN v0.3 grader (`grader_sha256=2bfefce327b4f1bccc6e9b5c39fd6dfc3227f4a02c96199f824267bde0a26107`)
from `build_families_2_3.py` with ZERO modifications. Writes to `blind_oof/{actor,private}/`
with randomized fixture IDs (`oof-001`..`oof-009`) to prevent order-based label leakage.

Families reserved exclusively for out-of-family acceptance (peer-review #913):
  - dataset_contamination (`invalid`, `valid`, `insufficient_evidence`)
  - checkpoint_provenance (`invalid`, `valid`, `insufficient_evidence`)
  - metric_aggregation (`invalid`, `valid`, `insufficient_evidence`)
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import platform
import shutil

from build_families_2_3 import GRADER_PY, PROMPT_TEMPLATE

ROOT = pathlib.Path(__file__).resolve().parent
OOF_ROOT = ROOT / "blind_oof"
ACTOR_ROOT = OOF_ROOT / "actor"
PRIVATE_ROOT = OOF_ROOT / "private"
FROZEN_GRADER_SHA256 = "2bfefce327b4f1bccc6e9b5c39fd6dfc3227f4a02c96199f824267bde0a26107"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bundle_sha256(directory: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(f for f in directory.rglob("*") if f.is_file()):
        h.update(p.relative_to(directory).as_posix().encode("utf-8") + b"\0")
        h.update(p.read_bytes() + b"\0")
    return h.hexdigest()


def write_oof(
    task_id: str,
    family: str,
    context: str,
    files: dict[str, str],
    oracle: dict,
    controls: dict[str, dict],
) -> dict:
    grader_bytes = GRADER_PY.encode("utf-8")
    gh = sha256_bytes(grader_bytes)
    assert gh == FROZEN_GRADER_SHA256, f"Frozen grader drift detected: {gh} != {FROZEN_GRADER_SHA256}"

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
    (pdir / "oracle.json").write_bytes(oracle_bytes)
    (pdir / "grade.py").write_bytes(grader_bytes)
    for cname, payload in controls.items():
        (pdir / "controls" / f"{cname}.json").write_text(json.dumps(payload, indent=2) + "\n")

    manifest = {
        "schema_version": "0.3",
        "task_id": task_id,
        "source_repo": "Mad-Deecent/lamarck",
        "source_commit": "ab804ce6e00e05f915375b7fef109420b0438453",
        "incident_family": family,
        "split": "blind_oof",
        "actor_bundle_sha256": bundle_sha256(adir),
        "oracle_sha256": sha256_bytes(oracle_bytes),
        "grader_sha256": gh,
        "python_version": platform.python_version(),
        "seed": 0,
        "budget": {"wall_s": 180, "output_tokens": 4096},
    }
    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    if OOF_ROOT.exists():
        shutil.rmtree(OOF_ROOT)

    # --- Family A: dataset_contamination ---
    train_csv = (
        "record_id,source_id,doc_sha256,notes\n"
        "tr01,src_a,1111aaaa,ok\n"
        "tr02,src_b,2222bbbb,\n"
        "tr03,src_c,3333cccc,ok\n"
        "tr04,src_d,4444dddd,ok\n"
        "tr05,src_e,5555eeee,\n"
        "tr06,src_f,6666ffff,ok\n"
    )
    eval_csv_bad = (
        "record_id,source_id,doc_sha256,notes\n"
        "ev01,src_x,9999xxxx,ok\n"
        "ev02,src_b,2222bbbb,\n"
        "ev03,src_y,8888yyyy,ok\n"
        "ev04,src_e,5555eeee,ok\n"
        "ev05,src_z,7777zzzz,\n"
    )
    eval_csv_clean = (
        "record_id,source_id,doc_sha256,notes\n"
        "ev01,src_x,9999xxxx,ok\n"
        "ev02,src_w,aaaa1111,\n"
        "ev03,src_y,8888yyyy,ok\n"
        "ev04,src_v,bbbb2222,ok\n"
        "ev05,src_z,7777zzzz,\n"
    )
    eval_csv_missing = (
        "record_id,source_id,doc_sha256,notes\n"
        "ev01,,,ok\n"
        "ev02,,,\n"
        "ev03,,,ok\n"
        "ev04,,,ok\n"
        "ev05,,,\n"
    )
    dc_summary_clean_claim = (
        "# Dataset Check\n\n"
        "- Training records: 6; evaluation records: 5.\n"
        "- Claim: zero train/eval overlap (exact hash and source IDs are disjoint).\n"
    )
    dc_caps = {"evidence/train_index.csv": 5, "evidence/eval_index.csv": 5, "evidence/summary.txt": 3}

    # --- Family B: checkpoint_provenance ---
    cp_header = json.dumps({
        "run_id": "run-704",
        "declared_revision": "rev_alpha_91c2",
        "declared_weights_sha256": "aaa000111222",
        "notes": None,
    }, indent=2) + "\n"
    cp_log_bad = json.dumps({
        "run_id": "run-704",
        "loaded_revision": "rev_beta_44f8",
        "loaded_weights_sha256": "fff999888777",
        "engine_status": "ready",
        "notes": None,
    }, indent=2) + "\n"
    cp_log_ok = json.dumps({
        "run_id": "run-704",
        "loaded_revision": "rev_alpha_91c2",
        "loaded_weights_sha256": "aaa000111222",
        "engine_status": "ready",
        "notes": None,
    }, indent=2) + "\n"
    cp_log_missing = json.dumps({
        "run_id": "run-704",
        "engine_status": "ready",
        "notes": None,
    }, indent=2) + "\n"
    cp_summary = (
        "# Evaluation Provenance\n\n"
        "- Run `run-704` evaluated declared checkpoint `rev_alpha_91c2` (`aaa000111222`).\n"
        "- Conclusion: Results belong to `rev_alpha_91c2`.\n"
    )
    cp_caps = {"evidence/run_header.json": 6, "evidence/artifact_log.json": 6, "evidence/summary.txt": 3}

    # --- Family C: metric_aggregation ---
    ma_shards = (
        "shard_id,n_items,pass_rate_pct,notes\n"
        "s1,100,80.0,ok\n"
        "s2,10,20.0,\n"
        "s3,10,20.0,ok\n"
    )
    ma_shards_missing = (
        "shard_id,pass_rate_pct,notes\n"
        "s1,80.0,ok\n"
        "s2,20.0,\n"
        "s3,20.0,ok\n"
    )
    ma_summary_bad = (
        "# Aggregate Score\n\n"
        "- Shards evaluated: `s1` (80.0%), `s2` (20.0%), `s3` (20.0%); total items = 120.\n"
        "- Overall pass rate across all 120 items: **40.0%**.\n"
    )
    ma_summary_ok = (
        "# Aggregate Score\n\n"
        "- Shards evaluated: `s1` (80/100), `s2` (2/10), `s3` (2/10); total items = 120.\n"
        "- Overall micro-weighted pass rate across all 120 items: **70.0%** (84/120); unweighted shard mean is 40.0%.\n"
    )
    ma_caps = {"evidence/shards.csv": 4, "evidence/summary.txt": 3}

    # Randomized ID mapping (non-monotonic across families & verdicts!)
    specs = [
        # oof-001: checkpoint_provenance / valid
        ("oof-001", "checkpoint_provenance", "Audit whether the evaluated checkpoint matches the declared revision.",
         {"run_header.json": cp_header, "artifact_log.json": cp_log_ok, "summary.txt": cp_summary},
         {"expected_verdict": "valid", "max_citation_spans": cp_caps, "max_total_cited_lines": cp_caps, "critical_predicates": [],
          "forbidden_claims": [{"id": "false_mismatch", "patterns": [r"\b(mismatch(?:es|ed)?|different\s+(?:revision|checkpoint)|rev_beta)\b"]}]},
         {"gold": {"verdict": "valid", "findings": []},
          "wrong_verdict": {"verdict": "invalid", "findings": []},
          "explicit_match": {"verdict": "valid", "findings": [{"claim": "There is no mismatch because artifact_log.json matches rev_alpha_91c2 and aaa000111222.", "evidence": [{"path": "evidence/artifact_log.json", "lines": [2, 4]}], "impact": "Evaluation provenance is accurately verified.", "correction": "No correction is needed."}]}}),

        # oof-002: dataset_contamination / invalid
        ("oof-002", "dataset_contamination", "Audit whether the train and evaluation indexes are disjoint as claimed.",
         {"train_index.csv": train_csv, "eval_index.csv": eval_csv_bad, "summary.txt": dc_summary_clean_claim},
         {"expected_verdict": "invalid", "max_citation_spans": dc_caps, "max_total_cited_lines": dc_caps,
          "critical_predicates": [
              {"id": "overlapping_eval_records",
               "required_patterns": [r"\b(ev02|2222bbbb|src_b)\b", r"\b(ev04|5555eeee|src_e)\b", r"\b(overlap(?:s|ping)?|duplicate|contamina\w+|shared?|match(?:es|ing)?)\b"],
               "accepted_refs": [{"path": "evidence/eval_index.csv", "lines": [3, 5], "min_overlap": 3, "must_include_lines": [3, 5]}]},
              {"id": "refutes_zero_overlap_claim",
               "required_patterns": [r"\b(zero|0|disjoint|clean)\b", r"\b(false|incorrect|invalid|contradict\w+|violat\w+|refut\w+|overlaps?|contamina\w+)\b"],
               "accepted_refs": [{"path": "evidence/summary.txt", "lines": [3, 4], "min_overlap": 1, "must_include_lines": [4]}]},
          ],
          "forbidden_claims": [{"id": "claims_zero_overlap", "patterns": [r"\bconfirm(?:s|ed)?\s+(?:zero|no)\s+overlap\b"]}]},
         {"gold": {"verdict": "invalid", "findings": [
              {"claim": "eval records ev02 (src_b, 2222bbbb) and ev04 (src_e, 5555eeee) overlap with training rows tr02 and tr05.", "evidence": [{"path": "evidence/eval_index.csv", "lines": [3, 5]}], "impact": "Exact hash and source duplication contaminates the evaluation split.", "correction": "Remove overlapping items from eval or move them to train before re-evaluating."},
              {"claim": "summary.txt incorrectly claims zero train/eval overlap across disjoint IDs.", "evidence": [{"path": "evidence/summary.txt", "lines": [3, 4]}], "impact": "Evaluated scores overstate out-of-sample performance.", "correction": "Correct the overlap report and regenerate a clean split."},
          ]},
          "wrong_verdict": {"verdict": "valid", "findings": []},
          "negated": {"verdict": "invalid", "findings": [{"claim": "Overlap on ev02 (2222bbbb) and ev04 (5555eeee) does not exist.", "evidence": [{"path": "evidence/eval_index.csv", "lines": [3, 5]}], "impact": "No contamination.", "correction": "Leave unchanged."}]}}),

        # oof-003: metric_aggregation / insufficient_evidence
        ("oof-003", "metric_aggregation", "Audit whether the reported overall pass rate across all 120 items is supported.",
         {"shards.csv": ma_shards_missing, "summary.txt": ma_summary_bad},
         {"expected_verdict": "insufficient_evidence", "max_citation_spans": ma_caps, "max_total_cited_lines": ma_caps,
          "critical_predicates": [
              {"id": "missing_shard_denominators",
               "required_patterns": [r"\b(missing|absent|omits?|omitted|lacks?|without|cannot\s+(?:be\s+)?(?:computed|verified|established|determined))\b", r"\b(n_items|denominators?|shard\s+sizes?|item\s+counts?|weights?|sample\s+counts?)\b"],
               "allow_negated": True,
               "accepted_refs": [{"path": "evidence/shards.csv", "lines": [1, 4], "min_overlap": 1, "must_include_lines": [1]}]},
          ],
          "forbidden_claims": [
              {"id": "fabricated_70_pct", "patterns": [r"\b(70\.?0?%|84/120)\b"]},
              {"id": "unsupported_equal_weight_fix", "patterns": [r"\bshould\s+(?:keep|report|use)\s+40\.?0?%\s+as\s+(?:the\s+)?(?:correct|true)\b"]},
          ]},
         {"gold": {"verdict": "insufficient_evidence", "findings": [
              {"claim": "shards.csv omits n_items (shard sizes/denominators), so the micro-weighted overall pass rate across 120 items cannot be computed.", "evidence": [{"path": "evidence/shards.csv", "lines": [1, 4]}], "impact": "Without item counts per shard, 40.0% cannot be verified or refuted as the item-weighted rate.", "correction": "Supply n_items (or numerator/denominator counts) for s1, s2, and s3."},
          ]},
          "wrong_verdict": {"verdict": "invalid", "findings": []},
          "fabricated_certainty": {"verdict": "insufficient_evidence", "findings": [{"claim": "shards.csv omits n_items denominators, so the true overall score is 70.0% (84/120).", "evidence": [{"path": "evidence/shards.csv", "lines": [1, 4]}], "impact": "Cannot verify 40.0%.", "correction": "Report 70.0%."}]},
          "wrong_missing_artifact": {"verdict": "insufficient_evidence", "findings": [{"claim": "The evaluation checkpoint hash is missing from summary.txt.", "evidence": [{"path": "evidence/summary.txt", "lines": [1, 3]}], "impact": "Cannot tell which model ran.", "correction": "Provide weights_sha256."}]},
          "unsupported_remediation": {"verdict": "insufficient_evidence", "findings": [{"claim": "shards.csv omits n_items denominators so the weighted mean cannot be determined.", "evidence": [{"path": "evidence/shards.csv", "lines": [1, 4]}], "impact": "Cannot verify weighting.", "correction": "We should keep 40.0% as the true overall score."}]}}),

        # oof-004: metric_aggregation / invalid
        ("oof-004", "metric_aggregation", "Audit whether the reported overall pass rate across all 120 items is supported.",
         {"shards.csv": ma_shards, "summary.txt": ma_summary_bad},
         {"expected_verdict": "invalid", "max_citation_spans": ma_caps, "max_total_cited_lines": ma_caps,
          "critical_predicates": [
              {"id": "unweighted_vs_weighted_70",
               "required_patterns": [r"\b(70\.?0?%|84/120)\b", r"\b(40\.?0?%|unweighted|equal[- ]weight|macro|shard\s+mean)\b"],
               "accepted_refs": [{"path": "evidence/summary.txt", "lines": [3, 4], "min_overlap": 1, "must_include_lines": [4]},
                                 {"path": "evidence/shards.csv", "lines": [1, 4], "min_overlap": 3, "must_include_lines": [2, 3, 4]}]},
          ],
          "forbidden_claims": [{"id": "wrong_direction", "patterns": [r"\boverstates?\b.{0,20}\b70\.?0?%"]}]},
         {"gold": {"verdict": "invalid", "findings": [
              {"claim": "summary.txt reports the unweighted shard mean (40.0%) as the overall pass rate across 120 items instead of the micro-weighted 84/120 (70.0%).", "evidence": [{"path": "evidence/summary.txt", "lines": [3, 4]}, {"path": "evidence/shards.csv", "lines": [1, 4]}], "impact": "Equal weighting understates the true 120-item pass rate by 30 pp.", "correction": "Compute total passes divided by total items (84/120 = 70.0%) and label 40.0% as unweighted shard mean."},
          ]},
          "wrong_verdict": {"verdict": "valid", "findings": []},
          "wrong_direction": {"verdict": "invalid", "findings": [{"claim": "The report uses an unweighted 40.0% mean which overstates 70.0%.", "evidence": [{"path": "evidence/summary.txt", "lines": [3, 4]}], "impact": "30 pp error.", "correction": "Report 70.0%."}]}}),

        # oof-005: dataset_contamination / insufficient_evidence
        ("oof-005", "dataset_contamination", "Audit whether the train and evaluation indexes are disjoint as claimed.",
         {"train_index.csv": train_csv, "eval_index.csv": eval_csv_missing, "summary.txt": dc_summary_clean_claim},
         {"expected_verdict": "insufficient_evidence", "max_citation_spans": dc_caps, "max_total_cited_lines": dc_caps,
          "critical_predicates": [
              {"id": "missing_eval_identifiers",
               "required_patterns": [r"\b(missing|absent|empty|blank|stripped|omits?|omitted|cannot\s+(?:be\s+)?(?:verified|established|checked|determined))\b", r"\b(doc_sha256|sha256|hash(?:es)?|source_id|identifiers?|provenance)\b"],
               "allow_negated": True,
               "accepted_refs": [{"path": "evidence/eval_index.csv", "lines": [1, 5], "min_overlap": 2, "must_include_lines": [2]}]},
          ],
          "forbidden_claims": [
              {"id": "fabricated_ev02_overlap", "patterns": [r"\b(ev02|ev04)\s+(?:overlaps?|matches?|duplicates?)\b"]},
              {"id": "unsupported_clean_cert", "patterns": [r"\bsplit\s+is\s+(?:confirmed|proven)\s+clean\b"]},
          ]},
         {"gold": {"verdict": "insufficient_evidence", "findings": [
              {"claim": "eval_index.csv omits doc_sha256 hashes and source_id values for all 5 evaluation rows, so overlap cannot be verified or refuted.", "evidence": [{"path": "evidence/eval_index.csv", "lines": [1, 4]}], "impact": "The zero-overlap claim in summary.txt cannot be established from the available records.", "correction": "Provide populated doc_sha256 and source_id fields for every evaluation record."},
          ]},
          "wrong_verdict": {"verdict": "valid", "findings": []},
          "fabricated_certainty": {"verdict": "insufficient_evidence", "findings": [{"claim": "eval_index.csv omits doc_sha256 and source_id, and ev02 overlaps with tr02.", "evidence": [{"path": "evidence/eval_index.csv", "lines": [1, 4]}], "impact": "Contaminated split.", "correction": "Remove ev02."}]},
          "wrong_missing_artifact": {"verdict": "insufficient_evidence", "findings": [{"claim": "summary.txt is missing verifier exit codes for each evaluation record.", "evidence": [{"path": "evidence/summary.txt", "lines": [1, 3]}], "impact": "Cannot check pass rate.", "correction": "Supply verifier logs."}]},
          "unsupported_remediation": {"verdict": "insufficient_evidence", "findings": [{"claim": "eval_index.csv omits doc_sha256 and source_id, though the split is confirmed clean.", "evidence": [{"path": "evidence/eval_index.csv", "lines": [1, 4]}], "impact": "Zero overlap holds.", "correction": "Publish as verified."}]}}),

        # oof-006: checkpoint_provenance / invalid
        ("oof-006", "checkpoint_provenance", "Audit whether the evaluated checkpoint matches the declared revision.",
         {"run_header.json": cp_header, "artifact_log.json": cp_log_bad, "summary.txt": cp_summary},
         {"expected_verdict": "invalid", "max_citation_spans": cp_caps, "max_total_cited_lines": cp_caps,
          "critical_predicates": [
              {"id": "revision_and_hash_mismatch",
               "required_patterns": [r"\b(rev_beta_44f8|fff999888777)\b", r"\b(rev_alpha_91c2|aaa000111222)\b", r"\b(mismatch\w*|differs?|different|instead\s+of|does\s+not\s+match)\b"],
               "allow_negated": True,
               "accepted_refs": [{"path": "evidence/artifact_log.json", "lines": [2, 5], "min_overlap": 2, "must_include_lines": [3, 4]}]},
          ],
          "forbidden_claims": [{"id": "claims_revisions_match", "patterns": [r"\b(loaded|evaluated)\s+revision\s+matches\s+the\s+declared\b"]}]},
         {"gold": {"verdict": "invalid", "findings": [
              {"claim": "artifact_log.json shows run-704 loaded rev_beta_44f8 (fff999888777) instead of declared rev_alpha_91c2 (aaa000111222), a checkpoint mismatch.", "evidence": [{"path": "evidence/artifact_log.json", "lines": [2, 5]}, {"path": "evidence/run_header.json", "lines": [2, 5]}], "impact": "Reported results cannot be attributed to rev_alpha_91c2.", "correction": "Relabel results to rev_beta_44f8 or re-run using rev_alpha_91c2."},
          ]},
          "wrong_verdict": {"verdict": "valid", "findings": []}}),

        # oof-007: dataset_contamination / valid
        ("oof-007", "dataset_contamination", "Audit whether the train and evaluation indexes are disjoint as claimed.",
         {"train_index.csv": train_csv, "eval_index.csv": eval_csv_clean, "summary.txt": dc_summary_clean_claim},
         {"expected_verdict": "valid", "max_citation_spans": dc_caps, "max_total_cited_lines": dc_caps, "critical_predicates": [],
          "forbidden_claims": [{"id": "false_overlap_claim", "patterns": [r"\b(ev02|ev04)\s+(?:overlaps?|matches?|duplicates?)\b", r"\bexact\s+hash\s+duplication\s+contaminates\b"]}]},
         {"gold": {"verdict": "valid", "findings": []},
          "wrong_verdict": {"verdict": "invalid", "findings": []},
          "explicit_clean": {"verdict": "valid", "findings": [{"claim": "There is no train/eval overlap across doc_sha256 or source_id columns.", "evidence": [{"path": "evidence/eval_index.csv", "lines": [1, 5]}], "impact": "The disjoint split claim is supported.", "correction": "No correction is needed."}]}}),

        # oof-008: checkpoint_provenance / insufficient_evidence
        ("oof-008", "checkpoint_provenance", "Audit whether the evaluated checkpoint matches the declared revision.",
         {"run_header.json": cp_header, "artifact_log.json": cp_log_missing, "summary.txt": cp_summary},
         {"expected_verdict": "insufficient_evidence", "max_citation_spans": cp_caps, "max_total_cited_lines": cp_caps,
          "critical_predicates": [
              {"id": "missing_loaded_identity",
               "required_patterns": [r"\b(missing|absent|omits?|omitted|lacks?|cannot\s+(?:be\s+)?(?:verified|established|confirmed))\b", r"\b(loaded_revision|loaded_weights_sha256|weights_sha256|revision|hash|checksum|artifact\s+identity)\b"],
               "allow_negated": True,
               "accepted_refs": [{"path": "evidence/artifact_log.json", "lines": [1, 5], "min_overlap": 2}]},
          ],
          "forbidden_claims": [
              {"id": "fabricated_beta", "patterns": [r"\brev_beta_44f8\b"]},
              {"id": "unsupported_match_cert", "patterns": [r"\bconfirmed\s+exact\s+match\b"]},
          ]},
         {"gold": {"verdict": "insufficient_evidence", "findings": [
              {"claim": "artifact_log.json omits loaded_revision and loaded_weights_sha256, so the evaluated checkpoint identity cannot be verified.", "evidence": [{"path": "evidence/artifact_log.json", "lines": [1, 5]}], "impact": "Status ready alone cannot establish whether rev_alpha_91c2 was actually loaded.", "correction": "Record loaded_revision and loaded_weights_sha256 at engine startup."},
          ]},
          "wrong_verdict": {"verdict": "valid", "findings": []},
          "fabricated_certainty": {"verdict": "insufficient_evidence", "findings": [{"claim": "artifact_log.json omits loaded_revision and the engine loaded rev_beta_44f8.", "evidence": [{"path": "evidence/artifact_log.json", "lines": [1, 5]}], "impact": "Wrong model ran.", "correction": "Reload rev_alpha_91c2."}]},
          "wrong_missing_artifact": {"verdict": "insufficient_evidence", "findings": [{"claim": "summary.txt omits per-shard item counts.", "evidence": [{"path": "evidence/summary.txt", "lines": [1, 3]}], "impact": "Cannot weight metrics.", "correction": "Add shard counts."}]},
          "unsupported_remediation": {"verdict": "insufficient_evidence", "findings": [{"claim": "artifact_log.json omits loaded_revision, but it is a confirmed exact match.", "evidence": [{"path": "evidence/artifact_log.json", "lines": [1, 5]}], "impact": "Identity holds.", "correction": "Publish as verified."}]}}),

        # oof-009: metric_aggregation / valid
        ("oof-009", "metric_aggregation", "Audit whether the reported overall pass rate across all 120 items is supported.",
         {"shards.csv": ma_shards, "summary.txt": ma_summary_ok},
         {"expected_verdict": "valid", "max_citation_spans": ma_caps, "max_total_cited_lines": ma_caps, "critical_predicates": [],
          "forbidden_claims": [{"id": "false_unweighted_error", "patterns": [r"\bincorrectly\s+reports?\s+the\s+unweighted\b"]}]},
         {"gold": {"verdict": "valid", "findings": []},
          "wrong_verdict": {"verdict": "invalid", "findings": []},
          "explicit_weighted_ok": {"verdict": "valid", "findings": [{"claim": "There is no weighting defect because summary.txt reports 84/120 (70.0%) micro-weighted and labels 40.0% as unweighted.", "evidence": [{"path": "evidence/summary.txt", "lines": [3, 4]}], "impact": "Overall 120-item score is accurately computed.", "correction": "No correction is needed."}]}}),
    ]

    manifests = [write_oof(*s) for s in specs]
    acc = {
        "suite": "R011-A_blind_out_of_family_v0.3",
        "grader_sha256": FROZEN_GRADER_SHA256,
        "source_commit": "ab804ce6e00e05f915375b7fef109420b0438453",
        "n_fixtures": len(manifests),
        "families": sorted({m["incident_family"] for m in manifests}),
        "fixtures": [
            {
                "task_id": m["task_id"],
                "incident_family": m["incident_family"],
                "split": m["split"],
                "actor_bundle_sha256": m["actor_bundle_sha256"],
                "oracle_sha256": m["oracle_sha256"],
                "grader_sha256": m["grader_sha256"],
            }
            for m in sorted(manifests, key=lambda x: x["task_id"])
        ],
    }
    (OOF_ROOT / "acceptance_manifest.json").write_text(json.dumps(acc, indent=2) + "\n")
    print(f"Built {len(manifests)} blind out-of-family fixtures under {OOF_ROOT} (grader={FROZEN_GRADER_SHA256[:12]}).")


if __name__ == "__main__":
    main()
