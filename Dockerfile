# LeRealityNet in a fixed CPU environment: the tests, the harnesses and Rerun recordings.
# See docs/docker.md.
#
#   docker build -t lerealitynet .
#   docker run --rm lerealitynet                     # the list of harnesses
#   docker run --rm lerealitynet pytest -q           # the test suite
#   docker run --rm -v "$PWD/out:/app/out" lerealitynet python -m lrn.gate
FROM python:3.12-slim

ARG TORCH=2.16.0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
RUN pip install "torch==${TORCH}" --index-url https://download.pytorch.org/whl/cpu

# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY docker/constraints.txt docker/constraints.txt
COPY lrn/__init__.py lrn/__init__.py
RUN pip install -c docker/constraints.txt -e ".[test,viz,plots]"

COPY . .
RUN useradd --create-home lrn && mkdir -p out && chown -R lrn /app
USER lrn

# Rerun's web viewer and its data server, for `rerun --serve-web --bind 0.0.0.0 FILE.rrd`.
EXPOSE 9090 9876
CMD ["python", "-m", "lrn"]
