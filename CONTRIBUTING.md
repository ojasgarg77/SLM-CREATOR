# Contributing to SLM-CREATOR

Thanks for your interest in **SLM-CREATOR**. This repository builds a hybrid Python and Rust pipeline for an 80M-parameter small language model, including `tokenizer_core` and engineering records in `docs/decisions.md`.

## Contribution Scope

- **In scope:** Bug fixes, `tokenizer_core` (Rust) changes, Python data-pipeline and training changes, architecture/systems improvements, tests, and code changes that update relevant `docs/decisions.md` notes alongside implementation.
- **Out of scope:** Documentation-only PRs (typo fixes, README tweaks, or standalone doc edits without code changes). Open an issue instead if you spot a doc problem.

## Human-Reviewed Code Only

- Every pull request must be written or reviewed by a human before submission.
- Do not paste unreviewed, bulk-generated AI output or open PRs you cannot explain and defend line by line.
- Keep changes focused and reproducible; include commands, hardware/environment details (GPU/CPU/RAM), and before/after metrics whenever you touch tokenization speed, memory usage, or training behavior.

## Editing Existing Code (Comment Over Delete)

- When replacing or refactoring existing logic, **comment out the old code** with a brief reason/context instead of deleting it outright, so comparisons and rollback paths stay visible during review.
- Keep commented blocks clean and scoped to the lines you actually replaced—do not dump unrelated dead code into the repo.

## Workflow

1. Check existing issues or open a short one describing the bug, bottleneck, or proposed change.
2. Fork the repository and make your edits on whatever branch name works for you (no naming convention is enforced).
3. Run the relevant Rust (`tokenizer_core`) and Python checks locally before opening the PR.
4. Open a PR with:
   - What changed and why
   - Any commented-out fallback/legacy sections and why they were kept
   - Test/benchmark output (if applicable)

## Commit Messages

- No strict commit message convention (such as Conventional Commits) is required. Write a clear summary of what the commit does.

## Security & Dataset Issues

- Do not include sensitive data, private keys, or copyrighted/restricted training dumps in issues or PRs. Report concerns directly via GitHub issue or repository contact details.
