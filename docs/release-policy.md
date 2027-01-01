# Release policy

This repository follows **Conventional Commits** for commit messages and pull request titles. This file is the policy reference; the optional commit-msg hook and CI title check enforce the format.

## Commit messages

The subject line follows Conventional Commits:

```
type(scope)!: subject
```

Allowed types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. A `!` marks a breaking change; a `BREAKING CHANGE:` trailer in the body explains it. Merge commits are exempt.

The optional commit-msg hook (`scripts/install-hooks.mjs <repo> --with-commit-msg`) rejects non-conforming subjects. CI applies the same check to pull request titles.

## Decision log vs CHANGELOG vs RFC

- **Decision log** ([docs/decisions/](../docs/decisions/)) — for maintainers: *why* one meaningful alternative won. Use it for durable rationale, not as a change log. Append-only; supersede, never rewrite.
- **Release notes** — describe user-facing changes when a release process is adopted; do not duplicate decision rationale here.
- **Specs** ([docs/specs/](../docs/specs/)) — for risk-boundary work: intent, observable contract, implementation seams, verification, and evidence. A decision record captures durable alternatives; a spec captures the approved change contract.

## Release behavior

No release automation or publishing is configured by this policy. A Conventional Commit format check does not publish artifacts or change version numbers.

## Versioning

Versioning and release timing remain outside this repository's current governance configuration.
