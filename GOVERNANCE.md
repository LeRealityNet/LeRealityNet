# Governance

LeRealityNet is preparing for public release. Luc Leroy is its sole author and current maintainer.
He began the project at Noldor and continued it at Movendi. There is no established group
of external contributors or additional maintainers. The participation and review process below is
intended for the public repository once the launch setup is complete.

## Roles

- **Contributors:** people who report issues, review changes, or submit code, documentation or results.
- **Maintainers:** people listed in [MAINTAINERS.md](MAINTAINERS.md), responsible for reviewing changes,
  triaging issues, keeping the benchmark stable and preparing releases. There is currently one.
- **Lead maintainer:** Luc Leroy, responsible for decisions until more maintainers are appointed.

## Review process for the public repository

- **Everyday changes:** maintainer review and passing CI. With one maintainer, independent approval
  of the maintainer's own changes is not guaranteed; checks and the change rationale remain visible.
- **Benchmark changes:** anything that changes a reported number requires a new benchmark version
  in `docs/benchmark.md`, at least a week open for comment, and an explanation of the result change.
  While there is one maintainer, the lead maintainer records the decision and review limitations.
  Once there are at least two maintainers, two maintainer approvals are required.
- **Project-level decisions:** changes to this document, the licence, maintainership or the data
  policy are proposed for at least two weeks of comment. The lead maintainer records the decision
  and responds to objections. With multiple maintainers, consensus is sought before the lead
  maintainer resolves a disagreement.

Public discussion on GitHub issues and pull requests begins after publication.

## Becoming a maintainer

Sustained contributions and reviews can lead to a maintainer nomination. The lead maintainer
reviews nominations and records appointments in MAINTAINERS.md. Maintainers from other
organisations are welcome; no such appointments are claimed here. An inactive maintainer can move
to emeritus after a year and request to return.

## Results and the benchmark

Submitted results must follow `docs/benchmark.md`: disclose training data, seeds and any hidden
physics inputs, label ceiling baselines, and provide enough information to reproduce the run.
The maintainer can request reproduction before accepting a result.

## Code of conduct

Participants follow the [Code of Conduct](CODE_OF_CONDUCT.md). Reports go to luc@movendi.ai.
An independent escalation route must still be established before opening public participation.
