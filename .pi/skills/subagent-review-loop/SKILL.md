---
name: subagent-review-loop
description: Runs an iterative, multi-turn code review loop with a read-only pi subagent session until all findings are remediated or justified. Use when asked to review local branch changes with a subagent before merging or opening a PR.
---

# Subagent Review Loop

Use this skill to run a structured review-and-remediation loop over local repository changes using a persistent, read-only `pi` subagent session.

## Workflow Overview

1. **Validate locally first**: Ensure the working tree is clean, changes are committed on the feature branch, and `make check` and `make test` pass (the pytest configuration fails below 100% coverage) before invoking the reviewer.
2. **Select the reviewer model from `PI_MODEL`** (see pitfall 7): use `ollama-cloud/glm-5.4` when `PI_MODEL` starts with `google`, else `google-flex/gemini-4-hydrogen`. The launch snippet (step 4) implements the fallback to the alternate model in a fresh session on timeout/capacity failure.
3. **Round 1 — Initial review**:
   - Export the full branch commit log and diff (`git log --stat -p main..HEAD`) to a temporary file.
   - Derive a sanitized session slug (`slug=$(git branch --show-current | tr -cs 'A-Za-z0-9._-' '-')`; `--session-id` permits only `[A-Za-z0-9._-]`, so slashes in branch names like `fix/foo` must be replaced).
   - Launch `pi` in non-interactive mode (`-p`) with `--session-id "review-${slug}-v1"`, attaching the diff and review instructions via `@file` arguments.
   - Instruct the reviewer to return a numbered finding list (`1.`, `2.`, ...) with severity and `file:line` references, or `No findings.` when clean.
   - Scope rule: Pre-existing issues outside the changed code are out of scope **unless critical**. Require the reviewer to tag any such finding `[CRITICAL PRE-EXISTING]`. If one is reported, **stop the loop immediately and ask the user** how to proceed before modifying unrelated code.
4. **Remediate or justify every finding**:
   - For each numbered finding, either:
     - Implement a targeted fix, re-run local validation, and commit it cleanly on the branch; or
     - Gather concrete technical or empirical evidence explaining why no repository change is warranted.
5. **Round 2..N — Confirmation in the same session**:
   - Export the incremental fixup diff (e.g. `git show HEAD` or `git diff <prev-sha>..HEAD`) to a temporary file.
   - Re-invoke `pi` with the **exact same `--session-id`** so the reviewer retains full prior-turn context.
   - Provide a numbered disposition matching each prior finding (`1.`, `2.`, ...) alongside the attached incremental diff, and ask the reviewer to verify that all findings are resolved without introducing regressions.
6. **Terminate**: Repeat steps 4–5 until the reviewer responds with `No findings.` (zero unresolved blocking or actionable items).

## Launching `pi` Safely (Structural Guardrails)

Always invoke the review subagent using the following pattern:

```bash
set -euo pipefail
diff_file=$(mktemp /tmp/pi-review-diff-XXXXXX.patch)
prompt_file=$(mktemp /tmp/pi-review-prompt-XXXXXX.md)
trap 'rm -f "$diff_file" "$prompt_file"' EXIT

slug=$(git branch --show-current | tr -cs 'A-Za-z0-9._-' '-')

# Reviewer model selection (see pitfall 7)
case "${PI_MODEL:-}" in
  google*) reviewer_model=ollama-cloud/glm-5.4 ;;
  *)       reviewer_model=google-flex/gemini-4-hydrogen ;;
esac

git log --stat -p main..HEAD > "$diff_file"

cat <<'EOF' > "$prompt_file"
Review the attached branch diff (`main..HEAD`).

Validation already passing:
- <list checks already run, e.g. `make check`, `make test`, `make all-checks`>

Instructions:
- Inspect surrounding files as needed using `read`, `grep`, `find`, `ls`, and `tool_search` (for MCP documentation tools). Never read `.venv/` or `logs*/`.
- Check correctness, edge cases, exception handling (no `except Exception`, no diagnostic suppressions), adherence to `AGENTS.md` and `STYLE.md`, test coverage and the validity of test expectations, and documentation accuracy.
- Pre-existing issues outside the diff are out of scope unless critical; prefix any critical pre-existing issue with `[CRITICAL PRE-EXISTING]`.
- Output a numbered finding list (`1.`, `2.`, ...) with severity, `file:line` references, and rationale, or state `No findings.` explicitly if none exist.
EOF

# Launch with fallback to the alternate model on failure (see pitfall 7)
alternate_model=$(
  [ "$reviewer_model" = ollama-cloud/glm-5.4 ] \
    && echo google-flex/gemini-4-hydrogen \
    || echo ollama-cloud/glm-5.4
)

if ! systemd-run --user --scope --quiet --property=RuntimeMaxSec=180s \
  pi --model "$reviewer_model" \
    --provider aperture \
    --session-id "review-${slug}-v1" \
    -a \
    --tools read,grep,find,ls,tool_search \
    -p @"$diff_file" @"$prompt_file" \
    "Execute the review instructions in the attached prompt file."; then
  # Primary model failed (timeout/capacity); retry with the alternate model
  # in a fresh session (per pitfall 4).
  systemd-run --user --scope --quiet --property=RuntimeMaxSec=180s \
    pi --model "$alternate_model" \
      --provider aperture \
      --session-id "review-${slug}-v1b" \
      -a \
      --tools read,grep,find,ls,tool_search \
      -p @"$diff_file" @"$prompt_file" \
      "Execute the review instructions in the attached prompt file."
fi
```

For follow-up rounds, reuse the `--session-id` from the most recently
**completed** round (use `-v1` normally, or `-v1b` if the fallback path was
taken), write `git diff <prev-head>..HEAD > "$diff_file"`, write the numbered
point-by-point disposition into `"$prompt_file"`, and run the same command
(with the same fallback structure) against that session ID.

## `pi` CLI Pitfalls and Rationale

### 1. Never expose `bash` to a review subagent (`--tools read,grep,find,ls,tool_search`)
- **Failure mode**: When `bash` is available, models routinely omit the tool's `timeout` parameter and run unbounded commands (such as `find /*` across `/nix/store` and network mounts, or uncached `uv run` / `nix build` invocations). The call hangs until the outer harness timeout fires, and killing the outer `pi` process leaves grandchild shell processes reparented to the user service manager still consuming I/O and CPU.
- **Remediation**: Restrict tools with `--tools read,grep,find,ls,tool_search`.
  - Pre-computing `git log -p` in the parent agent and attaching `@"$diff_file"` removes any need for `git` shell calls, saving multiple turns of paginated diff inspection.
  - Built-in `read`, `grep`, `find`, and `ls` are fast, workspace-scoped, and strictly read-only (`bash`, `edit`, `write`, `codemode`, and `ask_user_question` are omitted from the allowlist).
  - Including `tool_search` preserves access to configured MCP servers (such as the Aperture tools) instead of forcing the reviewer to search the filesystem for information those tools provide.

### 2. Always wrap `pi` in `systemd-run --user --scope --property=RuntimeMaxSec=...`
- **Failure mode**: Plain `timeout` kills only its direct child process unless process groups are carefully managed; MCP servers or helper subprocesses can outlive an aborted run.
- **Remediation**: `systemd-run --user --scope --quiet --property=RuntimeMaxSec=180s` places the entire `pi` invocation tree in a transient user cgroup that systemd atomically terminates and reaps on completion or timeout.

### 3. Pass diffs and prompts via `@file`, never inline CLI strings
- **Failure mode 1 (shell quoting)**: Multi-line markdown prompts frequently contain backticks (`` ` ``), single quotes, and `$` tokens; escaping single quotes inside `'...'` (e.g. `\'\'`) prematurely closes quoting and causes bash to execute backtick command substitutions.
- **Failure mode 2 (`systemd-run` `$` / `${...}` argv expansion)**: `systemd-run` performs systemd environment-variable substitution on its command arguments before spawning `pi`. Inline prompt arguments containing Python f-string or shell snippets such as `{var}` or `$FOO` trigger `Invalid environment variable name evaluates to an empty string` warnings from systemd and corrupt or strip tokens from the prompt text seen by the reviewer.
- **Remediation**: Write prompts with `cat <<'EOF' > "$prompt_file"` (quoted heredoc prevents shell expansion) and attach them as `@"$diff_file" @"$prompt_file"` followed by a static, `$`-free message string so `systemd-run` receives only file paths and plain text in `argv`.

### 4. Sanitize `--session-id` slugs and do not reuse aborted sessions
- `--session-id <slug>` accepts only `[A-Za-z0-9._-]` (no slashes) and stores state at `~/.pi/agent/sessions/<encoded-cwd>/<timestamp>_<slug>.jsonl`. Always sanitize branch names (`tr -cs 'A-Za-z0-9._-' '-'`).
- If a `pi` run is killed mid-turn (e.g., by `RuntimeMaxSec`), the session JSONL ends with an incomplete assistant/tool turn. Start a fresh session ID (e.g., increment `-v1` to `-v2`) rather than resuming a truncated transcript; only reuse `--session-id` across cleanly completed turns.

### 5. Required headless flags (`-p` and `-a`)
- `-p` (`--print`) is required for non-interactive single-turn execution; without it, `pi` launches an interactive fullscreen TUI and blocks waiting for terminal input.
- `-a` (`--approve`) grants trust to project-local configuration (`AGENTS.md`, `.pi/mcp.json`, `.pi/skills/`) for the headless run so repository coding rules and MCP servers are loaded into the reviewer's context.

### 6. Model resolution (`--model ollama-cloud/glm-5.3-flash`)
- `pi --model <pattern>` matches `<provider>/<id>` or a model ID whose name itself contains a slash (e.g., `ollama-cloud/glm-5.3-flash` served by the `aperture` provider). Verify available model IDs with `pi --list-models <search>` if a model name fails to resolve; add `--provider <name>` only when disambiguating duplicate IDs across providers.

### 7. Reviewer model selection and fallback (`PI_MODEL`)
- Always select the reviewer model from the `PI_MODEL` environment variable
  (the harness model driving the current session) before launching `pi`:
  - If `PI_MODEL` starts with `google` (e.g., `google-flex/gemini-...`), use
    `ollama-cloud/glm-5.4`.
  - Otherwise, use `google-flex/gemini-4-hydrogen`.
For the two selection branches above this ensures the reviewer model differs
from the authoring agent; note the `*` branch defaults to
`google-flex/gemini-4-hydrogen`, which is distinct only when `PI_MODEL` is not
itself that model.
- If the first attempt fails due to timeouts or capacity issues (frequent with
  `google-flex/*` since it uses the flex tier), retry with the other model:
  fall back to `ollama-cloud/glm-5.4` when `google-flex/*` fails, or to
  `google-flex/gemini-4-hydrogen` when the `ollama-cloud/*` model fails.
- Implement this as an explicit fallback in the launch command (e.g.,
  `reviewer_model=ollama-cloud/glm-5.4` derived from a `PI_MODEL` case check,
  followed by a retry with the alternate model if `systemd-run`/`pi` exits
  non-zero). This selection and fallback logic is already implemented in the
  launch snippet under "Launching `pi` Safely (Structural Guardrails)" above.
- When falling back after a failed attempt, do **not** resume a possibly
  truncated session: start a fresh session ID (e.g., increment `-v1` to
  `-v1b`) per pitfall 4, and continue using that session ID for the
  confirmation rounds (see above).

The canonical launch snippet under "Launching `pi` Safely" above already
embodies this: it derives `reviewer_model` from `PI_MODEL` via a `case` check
and retries with `alternate_model` in a fresh session when `systemd-run`/`pi`
exits non-zero.

- When falling back after a failed attempt, do **not** resume a possibly
  truncated session: start a fresh session ID (e.g., increment `-v1` to
  `-v1b`) per pitfall 4, and continue using that session ID for the
  confirmation rounds (see above).
