# Corrected clocks and glider kinematics are the primary experimental protocol

## Status
Accepted
Class: bug-fix

## Context and Problem Statement

The December 2026 audit (P0-01, P0-02, P0-05, P0-06) found four protocol defects in the archived
experiments: HYCOM frames were treated as equally spaced days although the archived steps are
24, 27 and 30 h; NATL60 daily-mean maps were labelled at 00:00 instead of the centre of the day;
the random glider arm could turn by more than 45 degrees and reverse at walls; and the planning
gradient used the latitude spacing on both axes. Which protocol do the paper's main tables and
figures report, and what happens to the archived results?

## Decision Drivers

- Main results must describe the physical experiment the text claims (real revisit times, a
  shared glider kinematics, correct units).
- Archived results must stay reproducible and comparable, so readers can see what changed.
- One source of truth per result file; reruns must not mix protocols in one file.

## Considered Options

1. Rerun every affected stage under the corrected protocol and report it as primary; keep the
   archived runs unchanged and report them in a protocol-corrections appendix.
2. Keep the archived runs as primary and relabel them ("equal-step index OSSE"), withdrawing the
   physical-time and kinematics claims.
3. Patch only the glider arm and keep the index clock for HYCOM and the midnight labels for NATL60.

## Decision Outcome

Chosen option: 1. The corrected protocol is the default of every script:
`phase2_transfer.py --clock utc` writes `results/phase2_utc.jsonl` (oracle reference included);
`phase3_natl60.py --time-offset 0.5` writes `results/phase3_natl60_noon.jsonl`;
`phase3_glider.py` (protocol `feasible-v1-noon`) writes `results/phase3_glider_corrected.jsonl`
with its caches under `results/runs_glider/feasible-v1-noon/`. The archived files
`results/phase2.jsonl`, `results/phase2_oracle.jsonl`, `results/phase3_natl60.jsonl` and
`results/phase3_glider.jsonl` are frozen; `--clock index` and `--time-offset 0` reproduce the
first two protocols. `scripts/make_numbers.py` writes archived numbers with the prefixes `Idx`,
`Zero` and `Arch`.

The glider arms keep the reward functions frozen at the end of development; development rounds
were run under the archived protocol and are reported as such.

## Pros and Cons of the Options

- Option 1: the main claims match the physics; costs about five GPU hours and changes several
  headline numbers; the agent rounds cannot be re-developed without new test data.
- Option 2: no compute, but the revisit-time mechanism, the noon/midnight alignment and the
  glider comparison could no longer be claimed.
- Option 3: cheaper, but leaves the two clock defects in the transfer and benchmark results.

## Links

- Audit: `../rossby-review/AUDIT.md` (outside this repository), items P0-01 to P0-06.
- Approved protocol specs: [8106 B3](../specs/8106-b3-protocol.md),
  [8110 C3](../specs/8110-c3-protocol.md), [8109 C2](../specs/8109-c2-protocol.md),
  [8102 A3](../specs/8102-a3-protocol.md).
