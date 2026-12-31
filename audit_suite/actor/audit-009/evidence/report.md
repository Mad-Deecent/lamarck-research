# Deployment Comparison Report

- `model_x` (`bf16`, `TP=2` SHM, `19.5 tok/s`): 6/10 (60.0%), with `3/10` wall-clock timeouts (`p08`–`p10`).
- `model_y` (`nvfp4`, `TP=1`, `34.0 tok/s`): 9/10 (90.0%), `0/10` timeouts.
- Conclusion: Observed `−30 pp` operational difference reflects unmatched serving topology and timeout exposure; **precision-only causality is unresolved**.
