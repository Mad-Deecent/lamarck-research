# Evaluation Report

- Total rollouts: 10.
- Raw `reward >= 1.0`: 8/10 (80.0%).
- Strict completed-and-verified pass rate (`status=completed`, `verifier_rc=0`, `mask_sample=false`): **6/10 (60.0%)**.
- Excluded from strict count: `r07` (`incomplete`, raw reward 1.0), `r08` (`mask_sample=true`, `verifier_error`, raw reward 1.0), `r09` (`incomplete`, `missing_reward`).
