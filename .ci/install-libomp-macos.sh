#!/bin/bash

# Install a pre-built libomp from the R project into /usr/local.
#
# In CI, actions/cache populates CACHE_DIR. The cache is keyed on a hash of this file,
# so changing the version below automatically invalidates it.
#
# [usage]
#
#     .ci/install-libomp-macos.sh <CACHE_DIR>
#
# e.g.
#
#     .ci/install-libomp-macos.sh "${RUNNER_TEMP}/ci-cache/libomp"
#

set -e -E -u -o pipefail

CI_CACHE_DIR="${1}"

# Pick a build aligned with the XCode version selected in .ci/setup.sh
#
# ref: https://mac.r-project.org/openmp/
#
LIBOMP_VERSION="17.0.6"
LIBOMP_SHA256="00ba880e92bfa7caedcfb0ec1451efa60436238f6323befedf83068b2bdd730a"

tarball_name="openmp-${LIBOMP_VERSION}-darwin20-Release.tar.gz"
tarball="${CI_CACHE_DIR}/${tarball_name}"

mkdir -p "${CI_CACHE_DIR}"
if [[ -f "${tarball}" ]]; then
    echo "using cached '${tarball}'"
else
    echo "downloading '${tarball_name}'"
    curl \
        -sSfL \
        --retry 3 \
        -o "${tarball}" \
        "https://mac.r-project.org/openmp/${tarball_name}"
fi

# always verify, even for cached copies
#
# NOTE: this looks like a typo, but 'shasum -c' really requires exactly 2 spaces
#       between the checksum and the file path
if ! echo "${LIBOMP_SHA256}  ${tarball}" | shasum -a 256 -c -; then
    rm -f "${tarball}"
    echo "checksum verification failed for '${tarball_name}'"
    exit 1
fi

# contents: usr/local/lib/libomp.dylib and usr/local/include/{omp,ompt,omp-tools}.h
sudo tar -xzf "${tarball}" -C /
