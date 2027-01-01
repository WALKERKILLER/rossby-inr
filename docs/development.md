# Development

English is the working language of this repository. This document covers contributor setup, daily workflow, and the commands that matter. Commands live in the root [AGENTS.md](../AGENTS.md); durable decision rationale lives in [docs/decisions](../docs/decisions/).

## Prerequisites

- Git
- Python 3.12, uv, and Node.js 18 or newer

## Daily workflow

1. Pull, branch, or stack per the repository's branching convention (see [CONTRIBUTING.md](../CONTRIBUTING.md)).
2. Make the change; update the applicable spec, durable decisions, docs, and the smallest sufficient behavior evidence in the same change.
3. Run the relevant gates:
   ```sh
   node scripts/run-gates.mjs
   ```
   An authorized pre-commit capability enforces the same runner; run it early even when no hook is installed.
4. Run `uv run pytest`.
5. Run `uv run ruff check .` and `uv run ruff format --check .`.
6. Use a Conventional Commit subject and include a decision record reference when one changed.

## Optional local hooks

Hooks are not enabled by repository adoption. To enable the managed pre-commit and commit-msg hooks later, run `node scripts/install-hooks.mjs . --with-commit-msg` from the repository root. The pre-commit hook checks staged whitespace, materializes the Git index into a temporary directory, and runs the governance gates against that staged snapshot. The commit-msg hook validates the commit subject. Existing unmanaged hooks are preserved and reported as conflicts.

## Source attribution

When an implementation is materially derived from a paper, article, community post, benchmark, research report, or copied/adapted code, preserve that provenance at the closest stable repository location:

- For a local algorithm, formula, constant, workaround, or behavior, add a nearby `Source:` comment with a descriptive title, a stable URL or DOI, and what the implementation derived from it.
- For a cross-cutting design, link the implementation entry point to the owning decision record and list the external sources in that record's `## Links` section.
- For generated, vendored, copied, or adapted material, retain the source header or metadata and satisfy the applicable copyright, license, and NOTICE requirements; a citation does not replace license compliance.
- For mutable community pages, include the relevant version or section and an access date when it helps future readers recover the cited evidence.

Routine language idioms and standard-library usage do not need citations. A pull request, issue, prompt, or chat transcript may supplement repository provenance but is never its only home because it can become detached from the implementation.

Example:

```text
// Source: "Exponential Backoff and Jitter" — https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/
// Derived: full jitter prevents synchronized retries.
```

## Working tree

Governance files listed in `.repo-seed/manifest.json` are tracked by the governance manifest. The manifest records their hashes and capability ownership.

## Editing docs

Follow [docs/AGENTS.md](AGENTS.md): one home per fact, tutorials vs references, hygiene checklist.
