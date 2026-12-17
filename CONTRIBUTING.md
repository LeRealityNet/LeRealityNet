# Contributing

LeRealityNet is meant to be small enough to read in an afternoon and to run on a laptop. This guide
describes the contribution process. See [MAINTAINERS.md](MAINTAINERS.md) for contacts.

Luc Leroy is the sole author and current maintainer. He began the project at Noldor and
continued it at Movendi. Contributions that keep the project accessible will be welcome: new
predictors, benchmark tasks, better baselines, bug reports and clearer docs. See
[GOVERNANCE.md](GOVERNANCE.md) for the proposed review process and the
[Code of Conduct](CODE_OF_CONDUCT.md) for participation expectations.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[test,viz]"
pytest -q            # must pass
ruff check lrn tests examples scripts
```

## Ground rules

- **Numbers come from harnesses.** Every number in a doc names the command that printed it.
  `docs/results*.md` and `results/*.json` are generated; never edit them by hand. The tests rebuild
  the published tables from `results/*.json` and fail if one differs. Two analyses are written from a
  results file rather than generated, and say so at the top: `docs/results_e1d.md` and
  `docs/results_contact_split.md`.
- **Keep it CPU-friendly.** A full training run should stay within a few hours on a laptop CPU (v3:
  3.4 h), and each benchmark under a minute.
- **Keep the benchmark stable.** A change that moves a benchmark number (the world, the seeds, the
  metrics) needs a new benchmark version in `docs/benchmark.md` and a note in the pull request.
- **Tests.** A bug fix comes with a regression test. `tests/` has examples: the belt-end teleport,
  and the frozen sigma head.

## Signing off your commits (DCO)

New contributed commits must carry a `Signed-off-by:` line, certifying the
[Developer Certificate of Origin](https://developercertificate.org/): that you wrote the change, or
otherwise have the right to submit it under the project's licence. Add it with:

```bash
git commit -s -m "..."
git rebase --signoff main       # to sign off commits you already made
```

The included DCO workflow checks pull-request commits for a sign-off line. Enabling it and making
it a required check are launch tasks; this guide does not assert that hosted checks are active.
Existing historical commits have not been retroactively signed off. There is no separate
contributor agreement: you keep the copyright on your contributions.

## Pull requests

Open an issue first for anything larger than a fix, so the approach can be agreed before the work.
The maintainer reviews pull requests. Benchmark changes follow the review and notice requirements
in [GOVERNANCE.md](GOVERNANCE.md), including the current single-maintainer arrangement.

## Submitting a result

Open a pull request that adds your predictor (or a link to it) and the regenerated
`results/*.json` and `docs/results*.md`. Follow the rules in `docs/benchmark.md`: no hidden
physics as input unless the row is labelled as a ceiling; train on the train split only; 3 seeds.

## License

Contributions are licensed under the project's [Apache License 2.0](LICENSE): what you submit is
under the same licence, including the patent licence described in section 3.

Thanks!
