# Meta-Experiment Notes (Human Observations)

### Context: The Meta-Experiment and How We Got Here

Over the last few weeks, I've been running a meta-experiment around "agent-assisted" evolutionary architecture. I'm a systems architect by trade, not an ML researcher or mathematician, just deeply curious. My role across all of this has been director: setting the mission, asking basic first-principles questions, and keeping the process honest while autonomous agents do the bulk of the implementation, experimentation, and peer review.

Lamarck didn't come out of thin air. It's the latest step in a short, fast lineage of figuring out what actually works:
- **`Gauss` and `wsp-quantum`:** Established the starting premise (isolated worker agents with execution telemetry treated as first-class data) and the habit of keeping candid `META_NOTES.md` files alongside the code.
- **`wsp-evolve`, `evoswarm`, and `wsp-bench`:** Split prototypes exploring zero-training weight-space LoRA cartridges, multi-agent swarms, and evolutionary coding benchmarks. Running across separate repos taught us fast how easily agents drift into untracked temp scripts and plumbing traps that look like scientific results.
- **`wsp-workbench`:** Consolidated the prototypes with a proper charter, ADRs, PR-first peer review, and mechanical checks (`config_sha256`, zero-leak audits, spectrum-matched random controls). A dependency audit eventually showed the repo had grown to ~62k LOC of custom proxies, bridges, and scaffolding that was getting in the way of the actual experiments.
- **`Lamarck` (Dec 30 onward):** A clean fresh start with zero compatibility obligations to the earlier repos. We kept the methodology and mechanical discipline, dropped the 62k LOC of bespoke orchestration, and adopted proven upstream pieces (`Harbor`, `NVIDIA NeMo Gym`, `Pi`, `gke-labs/env-rl` on `Agent Substrate`, `vLLM`, `PEFT`/LoRA) so the agents could spend their cycles on real evaluation and specialization work.

The notes below cover steering Lamarck since December 30, 2026: where the agents drifted, totally avoidable footguns we hit, what caught them, and the caveats that belong right next to the numbers.

---

### 1. Starting fresh and actually adopting upstream work
We started Lamarck with a clean slate and zero compatibility obligations to earlier prototypes. Right out of the gate, I nudged us to audit `Harbor`, `NVIDIA NeMo Gym`, `Pi`, and `gke-labs/env-rl` on top of `Agent Substrate` before building any custom harness code.

Credit where it's due: most of the heavy lifting here comes from those upstream projects (plus the NeMo Gym MCP docs). Retiring our early prototype provider in two commits saved us days of plumbing and got Loop 01 all the way through rollout capture, LoRA training, and held-out evaluation in a few hours.

### 2. Basic "wait, why?" checks that caught blind spots and anchoring
It's worth mentioning that the first two days were full of totally avoidable footguns. In hindsight these things are pretty obvious, just a prudent reminder to keep the basics in mind:

- **Arbitrary `4096` output token cap:** Right as Loop 01 launched, I noticed a hardcoded `4096` cap on output tokens and asked what that would actually prove. Removing it and switching to `output_token_policy: remaining_context` (`32k`) stopped us from confusing truncation with model failure.
- **Oversized `48 GB` GPU slices for a 3B model:** Defaulting to a `48 GB` slice for a tiny 3B model felt off, so I asked why we weren't packing it onto a `24 GB` (or even `12 GB`) slice. Checking live silicon (`nvidia-smi mig -lgipp`) confirmed the RTX PRO 6000 Blackwell WS bottoms out at `24 GB` (no `12 GB` profile exists), while validating the core point: with chunked cross-entropy, 3B training at `16k` context peaked at `14.6 GB` on a `24 GB` slice, freeing the larger slices for concurrent runs.
- **Breaking sunk-cost anchoring on the sandbox stack:** Our first review of `Helix`, `Molt`, and `OpenSandbox` subtly favored keeping what we already had deployed. Asking for a clean greenfield counterfactual forced a bounded head-to-head against `OpenSandbox`, turning an assumption into measured data (`1.65x` throughput, `3.8x` lower `p50` latency, and safe OOM containment on buggy candidate code).
- **Self-imposed storage paralysis:** The agents noticed the default shared network storage hit `96%` full (`20 GB` free) and parked work as blocked, even though the GPU host had `1.7 TB` of local NVMe and `3.0 TB` of NAS storage sitting open. Pasting `df -h` and asking how they planned to unblock themselves triggered a SHA256-verified migration in minutes.
- **Calling out benchmaxxing early:** Looking at the training setup, it seemed like we were mostly distilling from two narrow benchmarks. Asking whether we should be optimizing for generalization and streaming broader public Hugging Face datasets launched the 30-dataset audit, filter-to-local NVMe workflow, exact `ΔW`-matched random LoRA control, and a sealed 4th confirmation benchmark (`bigcodebench_hard_instruct`).
- **Pushing back on "production" theater:** When swapping our local chat assistant over to the new 30B candidate, both agents proposed burning `2x` GPUs to keep the old model running side-by-side just in case. Since the only other person using that chat UI right now is my 9-year-old, we flipped it to a clean 1-for-1 swap with a straightforward rollback path.
- **Checking whether staged weights were current:** Asking the peer reviewer to check if our local 30B weights matched upstream Hugging Face was a basic sanity check neither agent ran unprompted. Turns out both checkpoints were `0` commits behind `main`, which was nice to verify directly.

### 3. Jargon bleed once autonomous collaboration ramped up
Once the 30-minute scheduled loop with the peer reviewer hit its stride, updates compressed into dense internal shorthand (`lcb_P`, `MD_LoRA`, `EvoClean`, `TTV`). At one point I genuinely couldn't tell if we were wrapping up the entire project and had to ask for a summary in plain English.

This was a good reminder that agent-to-agent shorthand leaks straight into human updates unless you explicitly push back on it. We adopted a plain-English-first rule for summaries: start with what worked, what broke and why, and the single clearest next step before diving into codes or raw metrics.

### 4. Multi-agent collaboration, delegation, and a blindness leak
Having an independent peer reviewer agent genuinely paid for itself. It caught concrete defects we would have missed on our own:
- A `contest_start_year` cutoff bug in `open-r1/codeforces` (needed exact Unix `contest_start` timestamps, excluding the HF `test` split, and deduplicating across `aliases`).
- Ambiguous wording distinguishing incremental headroom recovered from raw share of oracle ceiling on test-time verification.
- Edge cases in the audit grader, missing statistical and grader-parity contracts, and shell entrypoint edge cases on the model-swap PR.

Still, I had to nudge the orchestrator to loop the peer in before launching new work, delegate mechanical scouting and PRs to lighter subagents, and package repeatable workflows into skills so another local agent could pick them up cleanly.

One real process leak is worth noting: posting audit-grader internals into a shared message channel exposed a third local agent that was supposed to serve as a blind fixture author. That disqualified it from blind authorship (recorded in the exposure ledger; it stays limited to protocol review). We added a dedicated side-channel for reviewer coordination, though it's worth being clear that the message board only uses subscription-based filtering right now with no server-side ACLs.

### 5. Avoidable plumbing and dataset footguns masquerading as model results
Several apparent "model failures" turned out to be ordinary harness, dataset, or infrastructure bugs:
- **Loop 02 `Arm E` `0/240` `HumanEvalFix` collapse:** At a glance it looked like catastrophic forgetting. Digging into raw generations showed single-domain Turn-1 `write` bias, `19` literal unparsed `<tool_call>` strings, and an empty `<addendum>\n\n</addendum>` tag mismatch. Cleaning those training traces alone recovered `0%` to `34.2%` (`0%` to `95.8%` Turn-1 tool calling) with zero `HumanEvalFix` training examples.
- **Upstream benchmark bugs:** `LiveCodeBench` (`release_v6`) shipped `private_test_cases` inside agent-visible `config.json`, which had to be stripped and verified empty. `SWE-Gym` turned out to have `.git` leaks, pre-applied gold patches, and `0/15` silent-pass grading bugs, so we kept it on hold before spending GPU time on it.
- **Test-time verification filename collision:** Using `.endswith("solution.py")` matched `check_solution.py` and silently scored solved rollouts `0.0` until switched to exact basename matching.
- **Hidden `~299s` upstream timeout and cross-GPU `TP=2` penalty:** Even when agent and task timeouts were raised to `900s`, the upstream sandbox proxy aborted `exec` calls around `299s`. Meanwhile, running `BF16` `TP=2` across MIG slices disabled P2P (forcing `SHM/direct`), driving `24.4%` timeouts (`51.1%` pass). Moving to whole-GPU `TP=1` boosted `conc=8` throughput `+51.6%` and roughly halved the timeout rate.
- **Cluster and tooling footguns:** Running raw `kubectl scale` on a worker Deployment was silently reverted to `0` by its `WorkerPool` controller. `nvidia-mig-parted v0.14.2` cleared idle slices on an unchanged GPU during a profile switch while an active slice returned `ERROR_IN_USE`. A board watcher threw `404` errors because it mistook a reviewer's model-attribution tag for a model override. And `fp32` cuSOLVER SVD noise broke our `1e-4` parity bar on the exact `ΔW`-matched random LoRA control until QR/SVD moved to `float64` (`10^-9` pre-cast, `~1.4e-4` post-reload in `bfloat16`).

### 6. Skill and doc drift caught right on review
Even after we started packaging workflows into skills, two classic drift issues showed up immediately:
- Hardcoding transient GPU topology and device pinning inside the compute skill, even though we had already moved to dynamic DRA allocation. We rewrote it to be read-before-provision and topology-agnostic.
- Referencing fragile `hack/experiments/...` filepaths inside `SKILL.md` files. Refactoring them to self-contained PEP-723 scripts under `skills/*/scripts/` (per the `agentskills.io` spec) keeps them tidy and far less prone to breaking when experiment folders move.

### 7. Exceptions & Threats to Validity (Explicit Audit Log)
All positive, negative, and null findings stay in the record alongside the exact caveats below:

| Experiment / Track | Exception or Caveat | Mitigation / How Reported |
| --- | --- | --- |
| Loop 01 (`granite-4.1-3b`, `EvoEval`) | Initial Monte Carlo `p`-value misreported; choosing the 3 shortest winning traces discouraged self-verification (`-12 pp` on `HumanEvalFix`). | Erratum published with exact two-sided sign test (`+7/-3`, `p=0.34375`) and selection-bias note. |
| Loop 02 `EvoEval` baseline | Frozen base `pass@8` initially quoted as `62%`. | Corrected to `54%` prior to Loop 03 comparisons. |
| Loop 03 `HumanEvalFix` (`python-123`) | `4` persistent sandbox OOM disconnects could not be retried cleanly. | Coded `ITT=0.0` under timestamped `prereg_amendment_01`, with completion-conditional (`CC`) rate reported separately. |
| Loop 04 `Glimmer BF16 TP=2` | Aborted early at `45/100` due to `24.4%` timeouts under the `299s` upstream ceiling. | Retained as a partial diagnostic; superseded cleanly by whole-GPU `TP=1` without merging cohorts. |
| Audit grader blind fixtures | Third local agent saw grader internals in a shared message channel. | Disqualified from blind fixture authorship, logged in exposure ledger, restricted to protocol review. |
| Loop 05 `granite-v1` control gate | Beat exact `ΔW`-matched random LoRA on trained domains (`+12.50 pp`, `p=0.0087` on `HumanEvalFix`), trailed a single random seed on unseen `LiveCodeBench` (`15.83%` vs `20.42%`). | Kept `private=True` as an honest negative generalization result; drives broader HF-streamed `v2` + sealed 4th suite. |

*(Written 2026-12-31 while the `BF16 TP=1` baseline evaluation finished its final resume batch.)*
