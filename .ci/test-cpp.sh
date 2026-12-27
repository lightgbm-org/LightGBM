#!/bin/bash

set -e -E -u -o pipefail

# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")"/test-common.sh

cmake_args=(
    -DBUILD_CPP_TEST=ON
    -DUSE_DEBUG=ON
)
if [[ $METHOD == "with-sanitizers" ]]; then
    cmake_args+=("-DUSE_SANITIZER=ON")
    if [[ -n $SANITIZERS ]]; then
        cmake_args+=("-DENABLED_SANITIZERS=$SANITIZERS")
    fi
fi

cmake -B build -S . "${cmake_args[@]}"
cmake --build build --target testlightgbm -j4 || exit 1

./testlightgbm || exit 1
