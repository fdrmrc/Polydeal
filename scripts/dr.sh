#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 'command to run in the polyDEAL container'" >&2
    exit 2
fi

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
image=$(docker build --quiet --target ci "$root/.devcontainer")

exec docker run --rm --init \
    --user "$(id -u):$(id -g)" \
    --env HOME=/tmp \
    --volume "$root:/builds/app" \
    --workdir /builds/app \
    "$image" /bin/sh -ec "$1"