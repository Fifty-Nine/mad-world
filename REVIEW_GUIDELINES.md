# REVIEW_GUIDELINES.md

Project-specific review criteria for the mad-world repository. These
criteria apply to any reviewer of this repository — a human, a PR review
agent, or an automated PR review agent.

## Repository context

This repository implements Mad World, a two-player geopolitical strategy
game modeled as a deterministic (seeded-RNG) simulation of rounds, bids,
operations, and crises. Core game state (the doomsday clock, GDP, and
influence) is managed as Pydantic models and mutated exclusively through
`GameEvent`s applied via `game.apply_event(event)`. The package is a
standard Python project managed with `uv` (optionally under the provided
Nix flake), with entry points `mad_world`, `mad_world_chat`, and
`mad_world_summarize` exposing the game CLI, the Ollama chat harness, and
the log summarizer.

## General review criteria (any reviewer)

### Blocking criteria — reject the change

Reject the change if it introduces any of the following.

#### 1. AGENTS.md scope violation or inaccuracy

`AGENTS.md` documents **agent-facing guidance only**: project context,
development workflow, and coding style. The game's behavior and design
rationale live in the code and its git commit messages — **the code is
the spec**. Documentation of the system must not accumulate in
`AGENTS.md`; every such entry goes stale and forces redundant doc edits
on unrelated refactors.

Reject the change if it does either of the following:

- **Dilutes or falsifies agent guidance.** The change makes the guidance
  sections (workflow, coding guidelines) inaccurate, or the change to
  `AGENTS.md`/`REVIEW_GUIDELINES.md` itself violates that scope policy
  by documenting game internals, the operation/card set, or detailed
  per-module behavior.
- **Leaves stated guidance inconsistent with reality.** Anything
  `AGENTS.md` affirmatively states that the change invalidates must be
  updated in the same change.

#### 2. Immediate breakage

Changes that would break the package, the checks, or the game on the next
run:

- Break the checks (`make check`: ruff lint/format, ast-grep scan,
  `ty check`; note mypy strict runs via pre-commit and also gates merge).
  Reviewers must catch what tooling cannot: e.g., dependency drift
  between `pyproject.toml` and the lockfile, or entry-point changes that
  silently drop the `[project.scripts]` wiring.
- Break the game loop or its public interfaces: core game state
  variables (`doomsday_clock`, `gdp`, `influence`) and their event-based
  mutation path; the `GameEvent` → `apply_event` pipeline; serialization
  via `model_dump_json()`; the CLI contract exposed by the
  `[project.scripts]` entry points (including JSON player configuration
  for `--alpha`/`--omega`).
- Break the test suite or remove coverage of the core invariants
  (event-routed state mutation, hidden-information exclusions when
  dumping player state to JSON, deterministic RNG behavior).

#### 3. Latent breakage

- Changes that would break on the next `uv lock` / `uv sync` or on the
  next Python point release (relying on behavior known to change, or
  pinning assumptions the lockfile does not enforce).
- Changes that exploit undefined Pydantic or pytest-asyncio behaviors
  (e.g., relying on model mutation semantics that Pydantic does not
  guarantee, or asyncio strict-mode ordering).

#### 4. Structural violations

The game's architecture rests on a small number of load-bearing rules;
violating them is treated as a correctness issue even when the code
appears to work:

- Direct mutation of core game state. All changes to `doomsday_clock`,
  `gdp`, and `influence` must be routed through the event logging
  mechanic: construct a `GameEvent` and apply it with
  `game.apply_event(event)`. Mutating these variables directly inside
  game-logic functions (e.g., `process_bid`, `resolve_operation`) is a
  blocking defect.
- Hidden-information leaks. Serialization that dumps player state with
  fog-of-war-relevant fields visible to the opposing player must use
  **Dynamic Exclusion** (nested dictionary exclusions passed to the
  `exclude` argument of `model_dump_json()`, so only the requesting
  player's fog is applied), not static `Field(exclude=True)` declarations
  baked into the model.
- Exception-handling discipline: `except Exception` or broad catches
  that swallow unrelated errors. Catch the specific expected exception
  subtypes and propagate the rest.
- Diagnostic suppressions (`# noqa:...`, `# type: ignore`) added without
  a priorly agreed justification. Investigate the root cause instead.

#### 5. Incorrect patterns and logic errors

The general reviewer criteria apply: logic errors, correctness issues,
incorrect patterns, missing edge cases, and architectural concerns.
When reviewing game-logic changes, do not assume existing test outcomes
are correct: reason through the mechanic from first principles
(influence budgets, clock impact, and GDP across rounds) to determine
the expected result. Flag issues introduced by the change, not
pre-existing bugs (unless the change makes them worse).

#### 6. Poor Comment Style

Code comments must be minimalistic and on point. Block comments are
forbidden except for structural, module-level documentation.

Module-level documentation comments should address the *what*, not the
*how* or *why*, unless the context is critical. Statement-level
documentation comments are forbidden except when the code itself has
surprising semantics.

### Proportionality

- Be proportional — do not demand rigor inconsistent with the rest of the
  codebase.
- Flag issues introduced by the change, not pre-existing bugs (unless the
  change makes them worse).
- Only flag issues the author would likely fix if aware of them.
- Do not flag trivial style issues; they are not enforced by tooling here
  but should match the surrounding code.
- **Do not duplicate other checks.** Ruff, ast-grep, `ty`/mypy, pre-commit,
  and the pytest suite (including its 100% coverage gate) cover structure
  and correctness basics; do not block on what they already catch.
