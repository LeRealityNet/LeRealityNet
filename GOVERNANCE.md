# Governance

LeRealityNet is preparing for public participation. Luc Leroy is the sole author and
maintainer. This document proposes arrangements for a future public project; it does not
describe an existing group of contributors or maintainers.

## Roles

- **Contributors:** anyone who opens an issue, reviews a pull request or submits code, docs or a
  result.
- **Maintainers** (listed in [MAINTAINERS.md](MAINTAINERS.md)): review and merge pull requests, triage
  issues, keep the benchmark stable and cut releases. Luc Leroy began the project at Noldor and
  continued it at Movendi; he is the sole current maintainer.
- **Lead maintainer:** breaks ties when consensus fails, and represents the project.

## How decisions are made

- **Everyday changes** (fixes, docs, new predictors, new tests): one maintainer's approving review,
  and CI passing.
- **Benchmark changes** (anything that moves a published number: the simulated world, seeds, splits,
  metrics; see `docs/benchmark.md`): a new benchmark version and at least a week open for comment.
  With one maintainer, the lead records the decision and review limitations; two approvals
  apply only once there are at least two maintainers.
- **Project-level decisions** (this document, the licence, adding or removing maintainers, the data
  policy): lazy consensus among maintainers over at least two weeks; if someone objects and it cannot
  be resolved, the lead maintainer decides and records why in the pull request.

Public discussion on GitHub issues and pull requests is planned after publication.

## Becoming a maintainer

A contributor with a sustained record of good contributions and reviews (as a rule of thumb, several
merged pull requests over at least three months) can be nominated by any maintainer. Maintainers
from organisations other than Movendi are actively welcome: the goal is that no single organisation
holds every seat once the project has an active community. A maintainer who is inactive for a year
moves to emeritus and can return on request.

## Results and the benchmark

The leaderboard and the result tables are only as good as their rules. Maintainers check that a
submitted result follows `docs/benchmark.md` (training data, seeds, no hidden physics as input unless
labelled a ceiling) and can ask for the run to be reproduced before merging it.

## Code of conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). Maintainers enforce it.
