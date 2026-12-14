# Branch Policy

GGUFusion uses two long-lived branches with different responsibilities.

## `stable`

`stable` is the public release branch.

It should contain:

- mature single-card surfaces
- curated docs that describe what the project really does today
- tests that protect the released scope
- no hard dependency on one specific remote machine or lab orchestration

It should not claim:

- released dual-GPU tensor parallel
- production-ready attention / sequence parallel
- machine-specific workflow automation as a generic user surface

## `dev`

`dev` is the active research branch.

It is allowed to contain:

- dual-GPU tensor-parallel prototypes
- remote benchmarking harnesses
- Wan / Flux workflow experiments
- unstable or host-specific tooling that is still useful for research

## Promotion Rule

Code moves from `dev` to `stable` only when all of the following are true:

1. the problem it solves is still part of the public project story
2. the surface can be explained without relying on one specific lab machine
3. there is repeatable evidence or regression coverage
4. it does not force unstable multi-GPU claims into the default release path
