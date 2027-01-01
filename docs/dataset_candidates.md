# Public HF Dataset Candidates — Granite 4.1 3B `v2` & Glimmer 1.5 30B `G2`

Live-verified snapshot taken via Hugging Face Hub API (`https://huggingface.co/api/datasets/<repo_id>`) and `datasets-server.huggingface.co` (`splits`, `size`, `first-rows`, `rows`, `info`). **Zero full datasets were downloaded.** All git SHAs, gating flags, licenses, row counts, and Parquet/JSONL sizes below are verified from live API responses.

---

## Plain-English Summary

We audited **30 public Hugging Face datasets** across two buckets: (1) generalist Python coding, algorithmic reasoning, debugging, and tool-use for **Granite 4.1 3B `v2`**, and (2) multi-turn agentic software engineering (SWE), terminal debugging, and executable verification for **Glimmer 1.5 30B `G2`** (plus Granite agentic transfer).

- **Best executable self-rollout pools (model solves inside our isolated sandbox):** `TIGER-Lab/AceCode-87K` (`mit`), `nvidia/OpenCodeInstruct` (`cc-by-4.0`, filtered slice), `open-r1/codeforces` (`cc-by-4.0`, `verifiable` split with contest date cutoff), and `nebius/SWE-rebench-V2` (`cc-by-4.0`, real GitHub issues with `FAIL_TO_PASS`/`PASS_TO_PASS`).
- **Best direct SFT / multi-turn agentic trajectory pools:** `SWE-bench/SWE-smith-trajectories` (`mit`, `tool` split with structured OpenAI `tool_calls`), `nvidia/Nemotron-Terminal-Corpus` (`cc-by-4.0`, `terminus-2` CLI traces), `open-thoughts/OpenThoughts-Agent-SFT-100K` (`apache-2.0`, `terminus-2` with `<think>` traces), `NousResearch/hermes-function-calling-v1` (`apache-2.0`), and `m-a-p/CodeFeedback-Filtered-Instruction` (`apache-2.0`).
- **Main caveat:** `KodCode/KodCode-V1` (and `-SFT-R1`) are **`cc-by-nc-4.0`** (non-commercial). Keep them out of any commercial/public-release default mix unless explicitly approved as research-only. Two requested datasets (`nvidia/Nemotron-Post-Training-Dataset-v2` and `Salesforce/xlam-function-calling-60k`) are **gated** (`401`), and `nebius/SWE-rebench-trajectories` returned **401** (use `nebius/SWE-rebench-openhands-trajectories` instead).

### Quick Comparison Table (Top 12 Live-Verified Candidates)

| # | Dataset (`repo_id`) | License | Gated | Total Rows | Size | Unit Tests | Tool Calls | Primary Role |
|---|---|---|---|---:|---:|:---:|:---:|---|
| 1 | `TIGER-Lab/AceCode-87K` | `mit` | No | 87,149 | 1.01 GB | Yes (`test_cases`) | No | Self-rollout + filtered SFT |
| 2 | `nvidia/OpenCodeInstruct` | `cc-by-4.0` | No | 5,000,000 | 6.86 GB | Yes (`unit_tests`) | No | Self-rollout + SFT stream filter |
| 3 | `open-r1/codeforces` | `cc-by-4.0` | No | 36,304 (8,338 `verifiable`/train) | 10.15 GB | Yes (official + gen) | No | Self-rollout (algo generalization) |
| 4 | `bigcode/self-oss-instruct-sc2-exec-filter-50k` | `odc-by` | No | 50,661 | 0.09 GB | Exec-filtered only | No | Lightweight SFT baseline |
| 5 | `PrimeIntellect/SYNTHETIC-1` | `apache-2.0` | No | 1,994,262 | 26.39 GB | Metadata (`verification_info`) | No | Filtered SFT (`score == 1.0`) |
| 6 | `m-a-p/CodeFeedback-Filtered-Instruction` | `apache-2.0` | No | 156,526 | 0.17 GB | No | No | Compact code/debug SFT |
| 7 | `NousResearch/hermes-function-calling-v1` | `apache-2.0` | No | 11,578 | 0.02 GB | No | Yes (JSON schema) | Function-calling anchor SFT |
| 8 | `KodCode/KodCode-V1` *(NC caveat)* | `cc-by-nc-4.0` | No | 487,432 | 2.64 GB | Yes (`test`) | No | Research-only self-rollout |
| 9 | `SWE-bench/SWE-smith-trajectories` | `mit` | No | 76,002 (24,100 `tool`) | 3.17 GB | Via `SWE-smith` | Yes (structured) | Direct agentic SWE SFT |
| 10 | `nebius/SWE-rebench-V2` | `cc-by-4.0` | No | 32,079 | 0.43 GB | Yes (`FAIL_TO_PASS`) | No | Agentic SWE self-rollout |
| 11 | `nvidia/Nemotron-Terminal-Corpus` | `cc-by-4.0` | No | 366,154 | 8.20 GB | No (post-exec traces) | Yes (`terminus-2`) | Direct CLI/debug SFT |
| 12 | `open-thoughts/OpenThoughts-Agent-SFT-100K` | `apache-2.0` | No | 94,334 | 1.75 GB | No (post-exec traces) | Yes (`terminus-2`) | Direct agentic debug SFT |

---

## Recommended Streaming-Filter Mixes

**Granite v2 seal (RESEARCH.md, R012)** — Keep `bigcodebench_hard_instruct` untouched, including during dedup. Screen only against the three reference exports below. DS-1000 remains optional and outside this pass.

Run `python3 curate_hf_v2.py executable REFS NEW_OUT` or use `sft` in a separate directory with HF `datasets` installed. Run offline fixtures with `python3 -m unittest test_curate_hf_v2`.

- Supply trusted JSONL exports named `evoeval.jsonl` (50), `humanevalfix.jsonl` (60), and `lcb_confirm.jsonl` (60). Each row needs `suite` matching the filename stem, unique string `id`, and `texts` with separate prompt, starter, solution and ancestry variants where available. Include integer Unix seconds `contest_start` for LCB. Verify IDs and export digests against the intended splits before freezing. Counts alone cannot establish identity.
- Proposed candidate pass takes the first eligible rows in pinned stream order within each source quota. Review order bias and AceCode test-count strata before freezing. Screen prompt and available answer text within each mix using NFKC, case folding, whitespace normalization and exact or ≥0.80 word 8-gram Jaccard matches. Short texts use exact matches only. This cannot rule out semantic rewrites or embedded excerpts.
- Require a completed `ledger.json` and verify its SHA256 against `candidates.jsonl`. Check source rejection counts and shortfalls before rebalancing. Rows carry source, config, offset, payload hash and `data` (prompt plus tests, answer or native messages). Codeforces includes official cases and a generated-case **count**. Join separate generated tests before claiming generated coverage.
- Before training, map native tool messages, enforce the 16k token cap, audit masks and match supervised tokens and optimizer updates. Training and fourth-suite evaluation remain on HOLD pending preregistration.

### 1A. Granite 4.1 3B `v2` — Pure Executable Self-Rollout Mix (~10k prompts)
For generating on-policy verified solutions in our isolated subprocess sandbox (`python -I -B`):
- **4,500 prompts** from `TIGER-Lab/AceCode-87K` (`mit`) — stratified by `test_cases` count (>= 5 tests) and deduped against the three reference exports.
- **3,500 prompts** from `nvidia/OpenCodeInstruct` (`cc-by-4.0`) — stream-filter Python tasks with `tests_execution_status` passing and `average_test_score >= 0.8`.
- **2,000 prompts** from `open-r1/codeforces` (`cc-by-4.0`, `verifiable` split) — use only `verifiable/train`, Unix `contest_start` strictly before the earliest protected LCB timestamp, executable rows, alias dedup and `rating <= 1800`.
- *(Optional research-only swap: replace 2,000 OpenCodeInstruct rows with `KodCode/KodCode-V1` `cc-by-nc-4.0` filtered to `benchmark_similarity < 0.5` and `gpt_pass_percentage` in `[0.2, 0.8]`.)*

### 1B. Granite 4.1 3B `v2` — HF-Augmented Direct SFT Mix (~18k examples)
Balanced generalization across coding, debugging, algorithmic reasoning, and tool calling (permissive licenses only):
- **5,000** verified Python rows from `nvidia/OpenCodeInstruct` (`cc-by-4.0`, stream-filtered `average_test_score == 1.0`).
- **4,000** rows from `PrimeIntellect/SYNTHETIC-1` (`apache-2.0`, `score == 1.0`, coding `task_type` only, length-capped to fit 16k context).
- **3,000** rows from `m-a-p/CodeFeedback-Filtered-Instruction` (`apache-2.0`, Python + debugging focus).
- **2,500** rows from `bigcode/self-oss-instruct-sc2-exec-filter-50k` (`odc-by`).
- **2,000** rows from `NousResearch/hermes-function-calling-v1` (`apache-2.0`, `func_calling` + `json_mode_agentic` mapped to `<tool_call>`).
- **1,500** resolved multi-turn trajectories from `SWE-bench/SWE-smith-trajectories` (`mit`, `tool` split, `resolved == True`, short/medium context <= 16k tokens) mapped to Pi's `bash` / `read` / `edit` tools.

### 2. Glimmer 1.5 30B `G2` — Agentic Debugging & Verification Mix (~14k trajectories / tasks)
Tailored for multi-turn SWE, shell debugging, test verification, and `muse_glimmer` (`<atem:invoke>`) / Pi `<tool_call>` transfer:
- **6,000** resolved trajectories from `SWE-bench/SWE-smith-trajectories` (`mit`, `tool` split, `resolved == True`) — clean OpenAI `tool_calls` mapped to `bash`/`read`/`write`/`edit` or `<atem:invoke>`.
- **4,000** clean trajectories from `open-thoughts/OpenThoughts-Agent-SFT-100K` (`apache-2.0`) — filter out rows containing `"Previous response had warnings"` / JSON parse errors; map `terminus-2` JSON commands to `bash` tool calls while preserving `<think>` traces.
- **2,500** trajectories from `nvidia/Nemotron-Terminal-Corpus` (`cc-by-4.0`) — prioritize `skill_based_medium` + `skill_based_mixed` (`enable_thinking` enabled) for diverse CLI debugging beyond GitHub repos.
- **1,500** executable task instances from `nebius/SWE-rebench-V2` (`cc-by-4.0`, Python only, `created_at` before eval cutoff) as **self-rollout verification targets** with `FAIL_TO_PASS` + `PASS_TO_PASS` tests.

---

## Detailed Live-Verified Candidate Cards

### 1. `TIGER-Lab/AceCode-87K`
- **Pinned `sha`:** `13216309a9f6cb40b60cb1a9750071efeac414ad`
- **Gating / License:** `gated: False` | `mit`
- **Splits & Size:** `default/train` — **87,149 rows**, **1.01 GB** Parquet. `datasets-server` `splits`/`size`/`first-rows`: **200 OK**.
- **Last Modified:** `2025-02-08` (28,561 downloads)
- **Schema & 1-row structure:** `['id', 'source', 'question', 'test_cases', 'inferences', 'context_messages']`. Row 0 has `question` (459 chars), `test_cases` (list of 17 test strings), `inferences` (list of 80 dicts with `completion`, `completion_id`, `model_name`, `pass_rate`), `context_messages` (1 message dict).
- **Executable unit tests:** **Yes** (`test_cases` assertion list).
- **Multi-turn tool calls:** No. Mapping effort: **N/A** (single-turn coding / self-rollout).
- **Contamination risk & dedup:** **Medium.** Synthesized/aggregated Python coding problems may overlap HumanEval/EvoEval/BigCodeBench phrasing. Require exact normalized prompt hash + 8-gram Jaccard dedup against `EvoEval`, `HumanEval`/`HumanEvalFix`, and `lcb_confirm`.
- **Fit recommendation:** **Executable self-rollout source** (primary) + filtered SFT (picking highest `pass_rate` completion). Target slice: **4.5k–10k** prompts streamed to local fast NVMe storage.

### 2. `nvidia/OpenCodeInstruct`
- **Pinned `sha`:** `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`
- **Gating / License:** `gated: False` | `cc-by-4.0`
- **Splits & Size:** `train/train` — **5,000,000 rows**, **6.86 GB** Parquet. `datasets-server` `splits`/`size`/`info`: **200 OK**. *(Note: `/first-rows` and `/rows` return 501/422 due to HF viewer 300 MB Parquet scan limit — stream Parquet shards directly with `datasets` / `pyarrow`.)*
- **Last Modified:** `2025-04-28` (98,025 downloads)
- **Schema (via `/info`):** `['id', 'input', 'output', 'domain', 'generation_algorithm', 'llm_judgement', 'unit_tests', 'tests_execution_status', 'average_test_score']`.
- **Executable unit tests:** **Yes** (`unit_tests`, plus pre-computed `tests_execution_status` and `average_test_score`).
- **Multi-turn tool calls:** No.
- **Contamination risk & dedup:** **Medium.** Large synthetic pool with diverse domains (`DS-1000`-style library code likely present). Require Python/domain filter + exact/n-gram dedup against the three reference exports.
- **Fit recommendation:** **Both** — Executable self-rollout source (**3.5k** prompts) and high-volume direct SFT stream-filter (**5k–20k** rows with `average_test_score == 1.0`).

### 3. `open-r1/codeforces`
- **Pinned `sha`:** `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`
- **Gating / License:** `gated: False` | `cc-by-4.0`
- **Splits & Size:** **36,304 rows**, **10.15 GB** Parquet total across 3 configs:
  - `default`: `train` (9,556 / 2.72 GB), `test` (468 / 0.04 GB)
  - `verifiable`: `train` (8,338 / 2.43 GB), `test` (422 / 0.03 GB)
  - `verifiable-prompts`: `train` (16,676 / 4.88 GB), `test` (844 / 0.06 GB)
  - `datasets-server` `splits`/`size`/`info` & `test` `/rows`: **200 OK**. *(Note: `default/train` hits viewer 501 scan limit; stream directly.)*
- **Last Modified:** `2025-05-19` (71,632 downloads)
- **Schema (via `/rows` on `verifiable/test`):** `['id', 'aliases', 'contest_id', 'contest_name', 'contest_type', 'contest_start', 'contest_start_year', 'index', 'time_limit', 'memory_limit', 'title', 'description', 'input_format', 'output_format', 'interaction_format', 'note', 'examples', 'editorial', 'rating', 'tags', 'testset_size', 'official_tests', 'official_tests_complete', 'input_mode', 'generated_checker', 'executable', 'generated_tests']`.
- **Executable unit tests:** **Yes** (`official_tests`, `generated_tests`, `generated_checker`, `executable` flag).
- **Multi-turn tool calls:** No.
- **Contamination risk & dedup:** High vs. LiveCodeBench. Require Unix `contest_start` strictly before the earliest protected LCB timestamp. Screen IDs, aliases and descriptions.
- **Fit recommendation:** **Executable self-rollout source** (`verifiable/train`, filter `executable == True`, `rating <= 1800`, strict Unix cutoff above). Target slice: **2k–5k** prompts.

### 4. `bigcode/self-oss-instruct-sc2-exec-filter-50k`
- **Pinned `sha`:** `356bb069eee815daa6e23e9a282eeefe1490ad44`
- **Gating / License:** `gated: False` | `odc-by`
- **Splits & Size:** `default/train` — **50,661 rows**, **0.09 GB** Parquet. `datasets-server`: **200 OK**.
- **Last Modified:** `2024-11-04` (43,490 downloads)
- **Schema & 1-row structure:** `['fingerprint', 'sha1', 'seed', 'response', 'concepts', 'prompt', 'instruction', 'id']`. Row 0: `instruction` (241 chars), `response` (851 chars), `concepts` (2-item list).
- **Executable unit tests:** **No** (pre-filtered by execution during dataset creation; no stored test column).
- **Multi-turn tool calls:** No.
- **Contamination risk & dedup:** **Low–Medium.** Derived from StarCoder2 OSS seed snippets; older (`2024-11`) so zero `release_v6` temporal leak. Still run n-gram dedup vs. `HumanEval`/`EvoEval`.
- **Fit recommendation:** **Direct SFT source** (lightweight Python anchor). Target slice: **2.5k–5k** rows.

### 5. `PrimeIntellect/SYNTHETIC-1`
- **Pinned `sha`:** `f08fe8ccdb5be7ea7d3645179aa0361a8ad0a37e`
- **Gating / License:** `gated: False` | `apache-2.0`
- **Splits & Size:** `default/train` — **1,994,262 rows**, **26.39 GB** Parquet. `datasets-server`: **200 OK**.
- **Last Modified:** `2025-02-21` (6,092 downloads)
- **Schema & 1-row structure:** `['response_id', 'problem_id', 'source', 'in_source_id', 'hf_dataset_name', 'task_type', 'prompt', 'gold_standard_solution', 'llm_response', 'verification_info', 'score', 'verification_result_info', 'metadata']`. Row 0 has `llm_response` (14,722 chars — long reasoning trace!) and `score: 1.0`.
- **Executable unit tests:** **Partial** (varies by `source` / `verification_info`; `score` provides pre-verified correctness).
- **Multi-turn tool calls:** No.
- **Contamination risk & dedup:** **Medium–High** (multi-source aggregator including competitive coding; inspect `hf_dataset_name`/`source` and block any eval sources + n-gram dedup).
- **Fit recommendation:** **Direct SFT source** (filter `task_type` to coding, `score == 1.0`, token-length cap for 16k Granite context). Target slice: **4k–10k** rows streamed.

### 6. `m-a-p/CodeFeedback-Filtered-Instruction`
- **Pinned `sha`:** `a08c213a9748c66c15d0225814be80a2e77adf4a`
- **Gating / License:** `gated: False` | `apache-2.0`
- **Splits & Size:** `default/train` — **156,526 rows**, **0.17 GB** Parquet. `datasets-server`: **200 OK**.
- **Last Modified:** `2024-02-26` (33,759 downloads)
- **Schema & 1-row structure:** `['query', 'answer', 'resource', 'lang']`. Row 0: `query` (300 chars), `answer` (606 chars), `resource` (12 chars), `lang` (6 chars).
- **Executable unit tests:** **No**.
- **Multi-turn tool calls:** No.
- **Contamination risk & dedup:** **Low vs. `release_v6`** (`2024-02`), **Medium vs. `HumanEval`/`DS-1000`** (classic OSS instruction mix). Deduplicate by normalized query + 10-gram overlap and filter `lang == "python"` / debugging resources.
- **Fit recommendation:** **Direct SFT source** (fast, compact Python instruction & bug-fix flavor). Target slice: **3k–8k** rows.

### 7. `NousResearch/hermes-function-calling-v1`
- **Pinned `sha`:** `dae3e1d28cfbcf4b915c04ea1e072030529b4bda`
- **Gating / License:** `gated: False` | `apache-2.0`
- **Splits & Size:** **11,578 rows**, **0.02 GB** Parquet across 5 configs (`func_calling_singleturn`: 1,893; `func_calling`: 1,893; `glaive_func_calling`: 5,209; `json_mode_agentic`: 1,342; `json_mode_singleturn`: 1,241). `datasets-server`: **200 OK**.
- **Last Modified:** `2026-01-03` (38,884 downloads)
- **Schema & 1-row structure:** `['id', 'conversations', 'tools', 'category', 'subcategory', 'task']`. Row 0: `conversations` (list of dicts with `from`/`value`), `tools` (JSON schema string, 2,438 chars).
- **Executable unit tests:** **No**.
- **Multi-turn tool calls:** **Yes** (multi-turn `func_calling` & `json_mode_agentic` configs). Mapping effort to Pi `<tool_call>` / `muse_glimmer` `<atem:invoke>`: **Low** (straightforward JSON-to-tag conversion; generic APIs, not bash/file editing).
- **Contamination risk & dedup:** **Low** (generic API function calling, not coding benchmarks).
- **Fit recommendation:** **Direct SFT source** (small tool-calling syntax/discipline anchor for Granite 4.1 3B `v2`). Target slice: **2k** rows.

### 8. `KodCode/KodCode-V1` *(Non-Commercial License Caveat)*
- **Pinned `sha`:** `97d81f0695ddd7c5c02bfe16436db9a17a4a21e5`
- **Gating / License:** `gated: False` | **`cc-by-nc-4.0`** *(non-commercial — also applies to `KodCode/KodCode-V1-SFT-R1`, sha `26c8a11c800d71b6c4bafe12a92c9090ef0b6214`, 483,437 rows, 4.62 GB)*
- **Splits & Size:** `default/train` (484,097 rows / 2.62 GB), `default/use_with_caution` (3,335 rows / 0.02 GB). `datasets-server`: **200 OK**.
- **Last Modified:** `2025-03-17` (44,968 downloads)
- **Schema & 1-row structure:** `['version', 'style', 'subset', 'question_id', 'question', 'solution', 'test', 'test_info', 'gpt_pass_sequence', 'gpt_pass_trial_num', 'gpt_difficulty', 'gpt_pass_percentage', 'trials', 'chosen_trial', 'metadata', 'benchmark_similarity', 'benchmark_instruction', 'benchmark_task_id', 'filter_reason']`.
- **Executable unit tests:** **Yes** (`test` pytest script + `test_info` docstring/signature metadata).
- **Multi-turn tool calls:** No.
- **Contamination risk & dedup:** **Built-in signal!** Includes `benchmark_similarity`, `benchmark_task_id`, and `use_with_caution` split. Drop `use_with_caution` completely and filter `benchmark_similarity < 0.5`, plus run our own dedup vs. `EvoEval` / `HumanEvalFix` / `release_v6`.
- **Fit recommendation:** **Research-only executable self-rollout source** (do **not** mix into commercial/permissive releases due to `cc-by-nc-4.0`). Target slice (if approved for research-only): **2k–10k** rows.

### 9. `SWE-bench/SWE-smith-trajectories`
- **Pinned `sha`:** `08e109b4a59eaeebf80e4675cd125d42e7ac99a4`
- **Gating / License:** `gated: False` | `mit`
- **Splits & Size:** **76,002 rows**, **3.17 GB** Parquet across 3 splits of `default`:
  - `tool`: **24,100 rows** (1.08 GB) — **preferred**
  - `xml`: 26,076 rows (1.08 GB)
  - `ticks`: 25,826 rows (1.02 GB)
  - `datasets-server`: **200 OK**.
- **Last Modified:** `2025-07-19` (60,902 downloads)
- **Schema & 1-row structure (`tool` split):** `['messages', 'instance_id', 'resolved', 'model', 'traj_id', 'patch']`. `messages` is a JSON-encoded string (e.g., 69,532 chars) containing OpenAI-style `role` (`system`, `user`, `assistant`, `tool`) and structured `tool_calls=[{'index': 1, 'function': {'arguments': '{"command": "..."}', 'name': 'bash'}, 'id': '...'}]`. Row 0: `model='claude-3-7-sonnet-20250219'`, `resolved=True`.
- **Executable unit tests:** **Via companion repo** `SWE-bench/SWE-smith` (`mit`, sha `ea6d7173829c7ec8fa16c22055699ff2e9188091`, 59,136 rows, 0.28 GB, with `FAIL_TO_PASS` & `PASS_TO_PASS`).
- **Multi-turn tool calls:** **Yes (native structured `tool_calls`).** Mapping effort to Pi 4-tool `<tool_call>` (`read`/`write`/`edit`/`bash`) and `muse_glimmer` (`<atem:invoke>`): **Low** — tool name `bash` maps 1:1; replace `/testbed` prompt boilerplate and parse `messages` JSON string cleanly.
- **Contamination risk & dedup:** **Low–Medium.** Repo-level bug-fix tasks; exclude any repo/file overlapping reference prompts if needed, and verify `instance_id` uniqueness before splitting.
- **Fit recommendation:** **Direct SFT/trajectory source** (top pick for both Glimmer `G2` and Granite agentic transfer!). Target slice: **6k** resolved rows for Glimmer `G2`, **1.5k** shorter rows for Granite `v2`.

### 10. `nebius/SWE-rebench-V2`
- **Pinned `sha`:** `d7608f017a29ab256400ad4b73d5248d97204966`
- **Gating / License:** `gated: False` | `cc-by-4.0`
- **Splits & Size:** `default/train` — **32,079 rows**, **0.43 GB** Parquet. `datasets-server`: **200 OK**.
- **Last Modified:** `2026-11-05` (178,257 downloads)
- **Schema & 1-row structure:** `['base_commit', 'created_at', 'image_name', 'instance_id', 'interface', 'language', 'license', 'patch', 'pr_description', 'problem_statement', 'repo', 'test_patch', 'FAIL_TO_PASS', 'PASS_TO_PASS', 'install_config', 'meta']`.
- **Executable unit tests:** **Yes** (`test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, `install_config.test_cmd`).
- **Multi-turn tool calls:** No (task instances, not trajectories — pair with `nebius/SWE-rebench-openhands-trajectories` for trajectories).
- **Contamination risk & dedup:** **Low** against our 5 coding benchmarks (PR-level tasks across diverse repos); filter `language == "py"` and check `created_at` + repo exclusion against any SWE evaluation split we adopt later.
- **Fit recommendation:** **Executable SWE self-rollout source** (for Glimmer `G2` verification in isolated containers). Target slice: **1.5k–3k** Python tasks.

### 11. `nvidia/Nemotron-Terminal-Corpus`
- **Pinned `sha`:** `67a3e039a1b07079c04dcf9d0d03fc5798e24fd9`
- **Gating / License:** `gated: False` | `cc-by-4.0`
- **Splits & Size:** **366,154 rows**, **8.20 GB** Parquet across 4 configs:
  - `dataset_adapters/train`: 226,313 rows (5.06 GB)
  - `skill_based_medium/train`: 89,343 rows (2.25 GB)
  - `skill_based_easy/train`: 44,809 rows (0.79 GB)
  - `skill_based_mixed/train`: 5,689 rows (0.10 GB)
  - `datasets-server`: `splits`/`size`/`info` **200 OK**; `/rows` **200 OK** on `skill_based_easy` & `skill_based_mixed` (`dataset_adapters` hits 501 scan limit).
- **Last Modified:** `2026-11-07` (108,737 downloads)
- **Schema (`skill_based_mixed/train`):** `['conversations', 'agent', 'model', 'model_provider', 'date', 'task', 'episode', 'run_id', 'trial_name', 'enable_thinking']` (plus `'source'` in `dataset_adapters`). Sample row uses `agent='terminus-2'`, `model='deepseek-ai/DeepSeek-V3.2'`, alternating `user`/`assistant` turns with `<think>...</think>` reasoning blocks.
- **Executable unit tests:** **No** (post-execution CLI traces).
- **Multi-turn tool calls:** **Yes (`terminus-2` JSON shell protocol).** Mapping effort to Pi `<tool_call>` (`bash`) / `muse_glimmer` (`<atem:invoke>`): **Medium** — parse `terminus-2` JSON command payloads into `bash` tool calls, convert `"New Terminal Output:"` user turns into tool-response turns, and preserve `<think>` reasoning.
- **Contamination risk & dedup:** **Low–Medium.** `dataset_adapters` adapts open Math/Code/SWE datasets, so filter `source` carefully or prioritize `skill_based_medium`/`skill_based_mixed` (fresh synthetic terminal tasks). Deduplicate initial user prompts vs. our locked suites.
- **Fit recommendation:** **Direct SFT/trajectory source** (CLI debugging, scripting, log analysis). Target slice: **2.5k–8k** rows.

### 12. `open-thoughts/OpenThoughts-Agent-SFT-100K`
- **Pinned `sha`:** `45fb28fcc38d352133cb28a1c8a43a2f14fea97b`
- **Gating / License:** `gated: False` | `apache-2.0`
- **Splits & Size:** `default/train` — **94,334 rows**, **1.75 GB** Parquet. `datasets-server`: **200 OK**.
- **Last Modified:** `2026-06-08` (4,080 downloads)
- **Schema & 1-row structure:** `['agent', 'conversations', 'date', 'episode', 'model', 'model_provider', 'result', 'run_id', 'task', 'trace_source', 'trial_name']`. Sample row: `agent='terminus-2'`, `model='hosted_vllm/glm'`, `conversations` length 32 with `<think>...</think>` reasoning + JSON terminal actions.
- **Executable unit tests:** **No** (post-execution traces).
- **Multi-turn tool calls:** **Yes (`terminus-2`).** Mapping effort: **Medium** — same `terminus-2` converter as `Nemotron-Terminal-Corpus`, **plus mandatory quality filter** because row 0 literally contains a harness warning (`"Previous response had warnings: Extra text detected before JSON object"`).
- **Contamination risk & dedup:** **Low–Medium.** Includes repo debugging traces (e.g., `pydicom` seen in row 0). Deduplicate initial prompt text against locked eval suites and drop any tasks containing known eval repo names if applicable.
- **Fit recommendation:** **Direct SFT/trajectory source** (clean `<think>` + multi-turn debugging). Target slice: **4k–10k** filtered rows.

---

## Notable Verified Runner-Ups (Backup Options)

| Dataset (`repo_id`) | Pinned `sha` | License | Rows / Size | Notes |
|---|---|---|---|---|
| `SWE-bench/SWE-smith` | `ea6d7173829c7ec8fa16c22055699ff2e9188091` | `mit` | 59,136 / 0.28 GB | Companion task/test repo for `SWE-smith-trajectories` (`FAIL_TO_PASS`, `PASS_TO_PASS`). |
| `nebius/SWE-rebench` | `89cdfbab4ab1bd8f5a658bb212d1b63624f4f881` | `cc-by-4.0` | 27,878 / 0.25 GB | V1 of `SWE-rebench-V2`. |
| `nebius/SWE-rebench-openhands-trajectories` | `35455389ab51bf5e2306bfd436ef72d0f98bf882` | `cc-by-4.0` | 67,074 / 2.08 GB | OpenHands traces (`resolved`, `model_patch`, `tools`). Viewer `/rows` hits 501 scan limit; stream Parquet directly. |
| `nvidia/Nemotron-Agentic-v1` | `ea36074628ef1a48692015d15980d3b9525d0b46` | `cc-by-4.0` | JSONL (449 MB + 5.34 GB) | Two raw JSONL files (`data/interactive_agent.jsonl`, `data/tool_calling.jsonl`). `tool_calling` hits viewer 501 Parquet cast error; stream JSONL directly. |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | `74e23eb6f830fef4a9e96a92f6f6262214cbb9a8` | `cc-by-4.0` | 25.66M / 203.39 GB | Ungated; useful splits are `code` (1.90M / 35.25 GB) and `tool_calling` (310k / 2.74 GB, structured `tool_calls`). |
| `open-thoughts/AgentTrove` | `b395a4307a2bc9950a90dc899438f149e115fc60` | `apache-2.0` | 1.70M / 19.55 GB | Mega-collection spanning `original_source` + `verifier_output` + `judgment`. Good future expansion pool. |
| `open-thoughts/OpenThoughts-Agent-v1-SFT` | `c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6` | `apache-2.0` | 15,209 / 0.11 GB | Smaller earlier version of `OpenThoughts-Agent-SFT-100K` (note: row 0 lacks `<think>` tags). |
| `R2E-Gym/R2E-Gym-V1` | `903d405799ac435061c41e72260c81ca5100f964` | `apache-2.0` | 8,101 / 1.66 GB | Executable dockerized SWE tasks (`R2E-Gym-Subset` is 4,578 rows / 0.94 GB, sha `2e8108ff`). |

---

## Skipped / Gated / Unavailable / Unset-License

- **Gated (`401 Unauthorized` without token / access approval):**
  - `nvidia/Nemotron-Post-Training-Dataset-v2` (sha `5c89e01d`, `gated: auto`, `cc-by-4.0`) — use ungated `v1` or `Nemotron-Terminal-Corpus`.
  - `Salesforce/xlam-function-calling-60k` (sha `26d14ebf`, `gated: auto`, `cc-by-4.0`) — use `NousResearch/hermes-function-calling-v1` or `nvidia/Nemotron-Post-Training-Dataset-v1` (`tool_calling` split).
- **Unavailable / `401` on Hub API:**
  - `nebius/SWE-rebench-trajectories` (`401`) — replaced by public `nebius/SWE-rebench-openhands-trajectories`.
- **Unset license metadata (`license: None` on HF card — skipped from primary picks until provenance verified):**
  - `open-r1/verifiable-coding-problems-python` (sha `b761a24a`, 35,735 rows, 2.69 GB)
  - `PrimeIntellect/verifiable-coding-problems` (sha `45220c92`, 144,169 rows, 10.81 GB)
  - `R2E-Gym/R2EGym-SFT-Trajectories` (sha `63ab4eb3`, 3,231 rows, 0.06 GB — custom `<function=search>` XML tags)
  - `PrimeIntellect/R2E-Gym-Subset-Verified` (sha `b91b703c`, 4,578 rows, 0.94 GB)
  - `open-thoughts/OpenThoughts-Agent-v1-RL` (sha `39ab7143`, 728 rows, 0.01 GB)
- **Non-commercial license caveat:**
  - `KodCode/KodCode-V1` and `KodCode/KodCode-V1-SFT-R1` (`cc-by-nc-4.0`) — documented above as research-only, excluded from permissive default mixes.
