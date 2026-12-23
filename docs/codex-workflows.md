# Codex CLI and OpenAI API workflows

This document describes how API credits from an open-source grant would be used, and what is already implemented in the repository.

## 1. What works today

- **`AGENTS.md`** at the repository root gives Codex CLI and other coding agents a reproducible verification contract (`pip install -e ".[test]"`, `pytest -q`, benchmark smoke command) and hard rules so agent-generated speedups cannot cheat the benchmark (no removing gates, no warmup in timing, no CPU fallback passed off as GPU timing).
- **`scripts/codex_pr_review.py`** calls the OpenAI Responses API (`https://api.openai.com/v1/responses`) on a git diff. It is specialized for this codebase's failure modes rather than generic style feedback:
  - unnoticed fallback from `DmlExecutionProvider` to CPU;
  - warmup frames or session creation included in timed loops;
  - recurrent `r1i..r4i` states reused across independent measured runs;
  - quality gates bypassed by threshold changes or missing metrics;
  - VRAM/RAM growth;
  - changed logic without tests.
- **`.github/workflows/pr-review.yml`** runs that review on same-repository pull requests **only if** the maintainer configures `OPENAI_API_KEY`. Fork pull requests never receive secrets, and the workflow runs nothing external when no key is present.
- **`scripts/codex_pr_review.py --dry-run`** and the CI workflow test prompt construction without network or API spend.

## 2. How API credits will be used

Credits fund three recurring maintainer costs:

1. **PR and issue review with OpenAI models.** Each pull request to this repo and to downstream integration examples (video pipelines, game background removal) gets a focused technical review. Credits cover token usage for diffs, issue reproduction logs and release-note drafts.
2. **Codex CLI benchmark-optimization sessions.** Using Codex CLI with OpenAI models on a dedicated dev machine to explore session options (`enable_mem_pattern`, `intra_op_num_threads`, memory reuse) and scheduling changes for 8 GB VRAM GPUs. Each candidate change is confined to a local branch and must pass `pytest` plus the benchmark quality gate on held-out clips before a human reviews the diff. No agent merges to `main` automatically.
3. **Cross-platform CI and test generation.** Generating and maintaining additional test cases (edge resolutions, odd dimensions, occlusions, long-sequence state drift) and triaging user-submitted benchmark reports from GPUs we do not own (AMD/Intel integrated graphics and older NVIDIA cards via DirectML). This is where external users' hardware diversity matters most: Codex helps turn user logs and failing configs into reproducible regression tests.

## 3. Guardrails

- Human sign-off before merge, release, or any external publication.
- Hard spend limits on the OpenAI API organization; PR review runs on same-repo PRs only so forks cannot burn credits.
- Synthetic unit tests never call the API and never upload footage; benchmark reports committed to `results/` contain only aggregate metrics and timings, never images.
