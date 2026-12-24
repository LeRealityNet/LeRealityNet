#!/usr/bin/env bash
# Publish the models or the Space to the Hugging Face Hub (see hub/README.md). Both are created
# private; nothing is made public from here. The Space is the static page hub/space/build.py makes.
set -euo pipefail
cd "$(dirname "$0")/.."
ORG=${ORG:-Movendi}
case "${1:-}" in
  models)
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    cp -R checkpoints/. "$stage/"
    rm -f "$stage/README.md"
    cp hub/model/README.md LICENSE NOTICE "$stage/"
    hf upload "$ORG/LeRealityNet" "$stage" . --repo-type model --private \
        --commit-message "Models from LeRealityNet $(git rev-parse --short HEAD)"
    ;;
  space)
    rm -rf out/hub-space
    python hub/space/build.py out/hub-space
    hf repos create "$ORG/LeRealityNet" --type space --space-sdk static --private --exist-ok
    hf upload "$ORG/LeRealityNet" out/hub-space . --repo-type space --private \
        --commit-message "Space from LeRealityNet $(git rev-parse --short HEAD)"
    ;;
  *)
    echo "usage: hub/publish.sh models|space"; exit 2 ;;
esac
