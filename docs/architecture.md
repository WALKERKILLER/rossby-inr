# Architecture

This document is the ordered map of the repository: composition, modules, seams, and extension points. Read it before changing structure. Per-module detail lives in the owning module's own documentation; durable decision rationale lives in [docs/decisions/](../docs/decisions/).

The Python package in `src/rossby_inr/` owns the QG solver, INR models, bandwidth rules, baselines, observation sampling, verification, and experiment support. Research entry points live in `scripts/`. Dataset provenance and preparation are documented in [docs/data.md](data.md). The English and Chinese paper sources live in `paper/` and `paper-zh/`. Reproducible figures live in `figures/`, and committed experiment outputs live in `results/`.

## Conventions

- New behavior goes on documented extension points; a decision record is required when a core-flow change chooses among meaningful alternatives.
- Preserve existing experiment commands and scientific scope when changing shared research code.
- Keep generated figures and paper numbers reproducible from the scripts that own them.

## Change procedure

1. Trace the current owners of the flow you change.
2. For a risk-boundary change, obtain an Approved spec in [docs/specs/](../docs/specs/).
3. Record durable design choices in [docs/decisions/](../docs/decisions/) when genuine alternatives exist.
4. Update this document and the owning module docs in the same change.
5. Run the gates; add the smallest sufficient evidence for the behavior and risk, not tests for line count.
