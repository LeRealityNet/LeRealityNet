# LeRealityNet in Docker

The image holds the repository, the shipped checkpoints and a fixed CPU environment (Python 3.12,
torch 2.16 CPU, the versions in `docker/constraints.txt`). It runs the tests, every harness and the
Rerun viewer, on Linux, macOS or Windows, with nothing else to install. It is built and tested by CI
and published from `main` for amd64 and arm64.

```bash
docker pull ghcr.io/lerealitynet/lerealitynet:latest
docker tag ghcr.io/lerealitynet/lerealitynet:latest lerealitynet      # a short name
# or build it from a checkout:
docker build -t lerealitynet .
```

## Tests and harnesses

```bash
docker run --rm lerealitynet                    # the list of harnesses
docker run --rm lerealitynet pytest -q          # the test suite, a few minutes
docker run --rm -v "$PWD/out:/app/out" lerealitynet python -m lrn.gate
docker run --rm -v "$PWD/out:/app/out" lerealitynet python -m lrn.train --seed 0 --world v1
```

Mount `out/` to keep what a harness writes (results, trained models, recordings). Without the
mount, it is lost when the container ends. The two tests that check what git tracks are skipped in
the image, which has no git checkout; CI runs them on the repository.

## Real takes

Mount a folder of takes (the format of [data_format.md](data_format.md), for example the extracted
[Movendi/conveyor-takes](https://huggingface.co/datasets/Movendi/conveyor-takes)) read-only:

```bash
docker run --rm -v PATH/TO/TAKES:/data:ro -v "$PWD/out:/app/out" lerealitynet \
  python -m lrn.demo /data/rec-20260923-213509 --save out/demo.rrd
```

## The Rerun viewer

Write a recording to `out/`, then serve the web viewer from the container and open the address it
prints (http://127.0.0.1:9090 with the data server's address in the URL) in a browser:

```bash
docker run --rm -v "$PWD/out:/app/out" lerealitynet python -m lrn.view --save out/showcase.rrd
docker run --rm -p 9090:9090 -p 9876:9876 -v "$PWD/out:/app/out" lerealitynet \
  rerun --serve-web --bind 0.0.0.0 out/showcase.rrd
```

Or open the `.rrd` file with a Rerun viewer installed on the host (`pip install rerun-sdk==0.47.0`,
then `rerun out/showcase.rrd`).

## Same numbers

Inside the image, `lrn.demo` on the take above gives the same scores as on macOS, and the test that
retrains a model and checks it is bit-identical (`test_training_is_reproducible`) passes.
