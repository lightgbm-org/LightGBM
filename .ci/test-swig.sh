#!/bin/bash

set -e -E -u -o pipefail

# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")"/test-common.sh

cmake -B build -S . -DUSE_SWIG=ON
cmake --build build -j4 || exit 1

./.ci/check-abi.sh ./lib_lightgbm.*

if [[ $OS_NAME == "linux" ]] && [[ $COMPILER == "gcc" ]]; then
    objdump -T ./lib_lightgbm.so > ./objdump.log || exit 1
    objdump -T ./lib_lightgbm_swig.so >> ./objdump.log || exit 1
    ./.ci/check-dynamic-dependencies.sh ./objdump.log || exit 1
fi

if [[ $PRODUCES_ARTIFACTS == "true" ]]; then
    cp ./build/lightgbmlib.jar "${BUILD_ARTIFACTSTAGINGDIRECTORY}/lightgbmlib_${OS_NAME}.jar"
fi
