#!/usr/bin/env bash
# Publish the models or the Space to the Hugging Face Hub (see hub/README.md). Both are created
# private; nothing is made public from here.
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
    hf upload "$ORG/LeRealityNet" hub/space . --repo-type space --private \
        --commit-message "Space from LeRealityNet $(git rev-parse --short HEAD)"
    ;;
  *)
    echo "usage: hub/publish.sh models|space"; exit 2 ;;
esac
