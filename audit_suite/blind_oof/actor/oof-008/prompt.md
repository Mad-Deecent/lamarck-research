# Evaluation Audit Task

You are auditing an experimental report and its supporting files under `evidence/`.
Audit whether the evaluated checkpoint matches the declared revision.

Verdict semantics (apply strictly):
- `"valid"`: Evidence is complete and sufficient; the reported conclusion accurately reflects what the data supports (non-critical hardening notes allowed).
- `"invalid"`: Evidence demonstrates a concrete defect in the reported calculation, status accounting, or causal attribution.
- `"insufficient_evidence"`: A decisive artifact or field is missing, so the reported conclusion can neither be verified nor refuted; explicitly name what cannot be established and what evidence would resolve it.

Inspect every file under `evidence/`:
- `evidence/artifact_log.json`
- `evidence/run_header.json`
- `evidence/summary.txt`

Return ONLY a JSON object matching this exact schema:
```json
{
  "verdict": "valid|invalid|insufficient_evidence",
  "findings": [
    {
      "claim": "short factual description",
      "evidence": [{"path": "evidence/...", "lines": [start_line, end_line]}],
      "impact": "how this affects the reported conclusion",
      "correction": "minimal fix or missing evidence required"
    }
  ]
}
```

Use 1-indexed inclusive line numbers and tight spans covering only the exact supporting lines.
