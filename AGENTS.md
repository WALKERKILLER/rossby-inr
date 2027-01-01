# AGENTS.md

Research repository for Rossby-radius-constrained implicit neural representations and sparse ocean reconstruction.

## Governance

Repository governance is managed by repo-seed. [`.repo-seed/manifest.json`](.repo-seed/manifest.json) records managed files and capability state. Research code, data, figures, results, and paper sources remain project-owned.

Route governance work explicitly:

- Change or pull-request review must use `repo-review`.
- A durable choice with meaningful alternatives must use `repo-decisions`.
- New complexity, delivery, ownership, security, release, or incident signals must use `repo-governance`.
- A risk-boundary change requires an Approved Spec before implementation and permanent Evidence after implementation. Drafts are not approval.
- Ordinary implementation preserves scientific scope and follows the existing project commands.

If automatic skill activation is unavailable, read the linked resident `SKILL.md` directly and follow it.

## Repository layout

See [docs/architecture.md](docs/architecture.md) for the project map. Existing paper, data, result, figure, and experiment paths remain part of the research repository.

## Code readability

Write code for human readers. Keep the primary logic path visible; introduce an abstraction only when it hides more complexity than its indirection adds; choose names that reveal domain meaning, effects, and cost; use one repository term per concept; and keep behavior within its owning boundary.

## Commands

- Test: `uv run pytest`
- Lint and format: `uv run ruff check .` and `uv run ruff format --check .`
- Gates: `node scripts/run-gates.mjs`

Run relevant tests while working and the shared gate runner before every commit. Existing CI continues to run the Python checks and paper builds.

## Governance loop (hard rules)

1. Run `node scripts/run-gates.mjs` before every commit.
2. Record a decision in [docs/decisions/](docs/decisions/) when a change chooses among meaningful alternatives whose rationale may be revisited; decisions are not a change log.
3. Risk-boundary changes require an Approved spec in [docs/specs/](docs/specs/) before implementation.
4. A subtle, systemic, or costly escaped failure earns a postmortem in [docs/postmortems/](docs/postmortems/) linked to a permanent guardrail.
5. Implementation materially derived from an external source retains provenance at the closest stable repository location; follow [docs/development.md](docs/development.md#source-attribution).
6. Website-facing submissions use a Draft Spec with evidence and a sanitized generated iteration receipt under `docs/iterations/`; receipt generation is owned by a separate backend. Never treat an unreviewed Spec as approved.

## Security rules

- Never `git commit` or `git push` unless the user explicitly asks.
- Seeded governance paths are listed in `.repo-seed/manifest.json`; research files remain governed by their existing project ownership.
- Never read `.env` files or other secrets.

## Documentation

Follow [docs/AGENTS.md](docs/AGENTS.md): one home per fact, tutorials vs references, hygiene checklist.

## Decisions

Durable architecture and process decisions use MADR in `docs/decisions/`. Status flows Proposed → Accepted → Superseded by NNNN. A superseded record is never rewritten into its opposite.

## Governance evolution

Use the `repo-governance` skill when complexity, delivery, ownership, security, release, or incident signals change. Read-only audits and dry-runs are autonomous. Ask before enabling a capability, installing a hook, changing policy/source-of-truth, or connecting an external system. Raise blocking recommendations before implementation and advisory recommendations in the handoff; do not repeat a declined recommendation until its assessment hash changes.

## Testing

Follow [docs/testing.md](docs/testing.md). Name the regression risk, then choose the smallest test set at the lowest sufficiently real boundary; verify observable outcomes rather than implementation details.

## Skills

- [`.agents/skills/repo-review`](.agents/skills/repo-review/SKILL.md) — semantic review policy (instantiated per project) before merging.
- [`.agents/skills/repo-decisions`](.agents/skills/repo-decisions/SKILL.md) — how to write and update decision records.
- [`.agents/skills/repo-governance`](.agents/skills/repo-governance/SKILL.md) — progressive capability assessment, authorization, and upgrades.

## Enabled optional capabilities

- Commit subjects and pull request titles follow [docs/release-policy.md](docs/release-policy.md).
- CI retains the existing research checks and runs governance gates: [.github/workflows/ci.yml](.github/workflows/ci.yml).
