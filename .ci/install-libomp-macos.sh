#!/bin/bash

# Install a pinned build of libomp from the R project into /usr/local.
#
# Homebrew no longer publishes bottles for Intel macOS, so 'brew install libomp'
# there compiles libomp (and its build dependency cmake) from source, which takes 30+ minutes.
#
# These builds are signed, universal (x86_64 + arm64), and support macOS 11+.
# Each one is matched to a range of Xcode versions; pick the one matching the Xcode
# selected in '.ci/setup.sh'.
#
# ref: https://mac.r-project.org/openmp/
#
# The tarball is kept in LIBOMP_CACHE_DIR, which CI restores with actions/cache.
# That cache is keyed on a hash of this file, so changing the version below
# automatically invalidates it.
#
# [usage]
#
#     .ci/install-libomp-macos.sh
#

set -e -E -u -o pipefail

LIBOMP_VERSION="17.0.6"
LIBOMP_SHA256="00ba880e92bfa7caedcfb0ec1451efa60436238f6323befedf83068b2bdd730a"
LIBOMP_CACHE_DIR="${LIBOMP_CACHE_DIR:-${HOME}/.cache/lightgbm-ci/libomp}"

tarball_name="openmp-${LIBOMP_VERSION}-darwin20-Release.tar.gz"
tarball="${LIBOMP_CACHE_DIR}/${tarball_name}"

mkdir -p "${LIBOMP_CACHE_DIR}"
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
if ! echo "${LIBOMP_SHA256}  ${tarball}" | shasum -a 256 -c -; then
    rm -f "${tarball}"
    echo "checksum verification failed for '${tarball_name}'"
    exit 1
fi

# contents: usr/local/lib/libomp.dylib and usr/local/include/{omp,ompt,omp-tools}.h
sudo tar -xzf "${tarball}" -C /
