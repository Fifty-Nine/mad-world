---
description: Implement a GitHub issue on a new branch with design grilling, per-commit subagent review, and PR output
argument-hint: "<issue> [notes]"
---
Begin working on GitHub issue ${1:-unspecified (ask the user which issue to work on)}. Collect all relevant context from this repository, the related issues listed under its "Blockers" section, and any comments on the selected issue. If a blocker issue is still open, stop and ask the user whether to work on the blocker first or proceed anyway; remove the `blocked` label once the issue's blockers have merged. Grill me on any unresolved design decisions (via `ask_user_question` when available, or ask directly) and start drafting changes in a new branch named `<kebab-case-summary>-<issue number>` (e.g. `add-llm-client-transport-189`).

Prefer targeted, isolated commits that address a specific concern rather than one large commit. In principle, each commit should still produce a valid and fully-functioning closure, though you do not need to go out of your way to validate intermediate closures beyond `make check` and `make test` (the suite enforces 100% coverage, so every commit must keep new code fully covered). The pre-commit hooks run ruff, ast-grep, ty, mypy, and pytest at commit time; fix what they report rather than bypassing hooks. Use the `subagent-review-loop` skill to validate each commit.

Dependencies are managed exclusively through `uv` (`uv add` / `uv remove`); never edit `uv.lock` or `pyproject.toml` dependencies by hand and never use `pip` or `venv`. The nix dev shell is built from the lock file, so after any dependency change verify the environment still builds.

Your final outputs should be one or more PRs against `main` and, where warranted, one or more user-approved follow-up GitHub issues (ask before creating issues). You may use this worktree at will, but do not push to `main` or to any branch not created for this issue, and do not merge PRs, without explicit user approval; assume the user may not be present at all times to provide approvals.

${@:2}
